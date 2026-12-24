"""
CodeGraph Service - Code Indexing and Search
===========================================

Indexes code repositories (GitHub) and provides intelligent code search.
Extracts symbols (functions, classes) and builds relationship graphs.
"""

import asyncio
import os
import re
import ast
import logging
import tempfile
import shutil
import threading
from array import array
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

from core.security.git_sanitizer import validate_git_url, validate_branch
from core.workspaces.audit_capture import changes_to, record_new
from modules.codegraph.project_checks import architecture_files, check_repository, public_source_url
from modules.codegraph.github_auth import GITHUB_HOST, resolve_github_token
from modules.codegraph.map_store import MapChange, embedding_column_size, hold_off_writes, write_map
from modules.codegraph.repository_scan import RepositoryScan, read_code_file, scan_repository
from services.native_github import inject_clone_token
from dataclasses import dataclass
import time

from sqlalchemy.orm import Session
from sqlalchemy import text

from modules.codegraph.query_log import log_query

logger = logging.getLogger(__name__)

EMBEDDING_BATCH = 100  # symbols in one call to the embedding provider
DEFAULT_BRANCH = "main"  # a project stored without a branch was cloned from it
WRITE_POLL_SECONDS = 0.5  # between two looks at whether a write of the project's map has ended

# The table holds every project's symbols. MATERIALIZED: the project's own are read first and then ranked, so
# that no vector index can answer with the nearest symbols of other projects, which the filter then drops.
_NEAREST_SYMBOLS = text("""
    WITH mine AS MATERIALIZED (
        SELECT id, symbol_type, name, qualified_name, file_path, line_number, signature, docstring, code_snippet,
               embedding <=> CAST(:embedding AS vector) AS distance
        FROM codegraph_symbols
        WHERE project_id = :project_id AND embedding IS NOT NULL
    )
    SELECT *, 1 - distance AS similarity FROM mine ORDER BY distance LIMIT :limit
""")


@dataclass
class CodeSymbol:
    """Represents a code symbol (function, class, etc.)"""
    symbol_type: str  # 'function', 'class', 'interface', 'variable'
    name: str
    qualified_name: str
    file_path: str
    line_number: int
    signature: str
    docstring: Optional[str]
    code_snippet: str
    metadata: Dict[str, Any]


@dataclass
class CodeRelationship:
    """Represents a relationship between code symbols"""
    from_symbol: str  # qualified name
    to_symbol: str    # qualified name
    relationship_type: str  # 'calls', 'imports', 'extends', 'implements', 'references'
    metadata: Dict[str, Any]


@dataclass
class ParseResult:
    """Result of parsing a single file"""
    symbols: List[CodeSymbol]
    relationships: List[CodeRelationship]  # NEW
    file_hash: str
    lines_of_code: int
    language: str


def _clone_into(folder: str, clone_url: str, options: Dict[str, Any], abandoned: threading.Event) -> None:
    """Run ``git clone``. Blocking: call it in a thread. A cancelled run sets ``abandoned`` and removes the
    folder without waiting for git, so what git wrote after that is removed here."""
    from git import Repo

    try:
        Repo.clone_from(clone_url, folder, **options)
    finally:
        if abandoned.is_set():
            shutil.rmtree(folder, ignore_errors=True)


class CodeGraphService:
    """
    CodeGraph service for indexing and searching code repositories
    """
    
    def __init__(self, db: Session):
        self.db = db
        
        # Use centralized embedding manager (reads from General Settings)
        from core.llm import create_embedding_manager
        self.embedding_manager = create_embedding_manager()
        logger.info(f"CodeGraphService using {self.embedding_manager.get_provider_info()['provider']} embeddings")
        
        # PRD-165 S4 (Q34): codegraph standardises on the in-DB pgvector path,
        # not the EnhancedVectorStore wrapper. semantic_search falls through to
        # the SQL pgvector query (the proven path) whenever _vector_store is
        # None — which is now always.
        self._vector_store = None
        
        # Initialize tree-sitter parser (PRD-62: 14+ language support)
        self._treesitter_parser = None
        try:
            from .parsers.treesitter_parser import TreeSitterParser
            self._treesitter_parser = TreeSitterParser()
            if self._treesitter_parser.available:
                logger.info("CodeGraphService using tree-sitter for multi-language parsing (14+ languages)")
            else:
                logger.warning("TreeSitterParser created but tree-sitter not available, using fallback parsers")
                self._treesitter_parser = None
        except Exception as e:
            logger.warning(f"TreeSitterParser not available, using legacy parsers: {e}")

        # Supported file extensions (expanded with tree-sitter support)
        if self._treesitter_parser and self._treesitter_parser.available:
            # Build from tree-sitter's supported languages
            self.language_extensions = {}
            for ext, lang in self._treesitter_parser.SUPPORTED_LANGUAGES.items():
                if lang not in self.language_extensions:
                    self.language_extensions[lang] = []
                self.language_extensions[lang].append(ext)
        else:
            # Fallback: original 3-language support
            self.language_extensions = {
                'python': ['.py'],
                'typescript': ['.ts', '.tsx'],
                'javascript': ['.js', '.jsx']
            }
        
        # Default exclude patterns
        self.default_excludes = [
            'node_modules', '__pycache__', '.git', '.venv', 'venv',
            'dist', 'build', '.next', 'coverage', '.pytest_cache',
            '*.pyc', '*.pyo', '*.pyd', '.DS_Store', '*.egg-info'
        ]
    
    async def index_github_project(
        self,
        project_name: str,
        github_url: str,
        branch: str = 'main',
        auth_token: Optional[str] = None,
        exclude_patterns: Optional[List[str]] = None,
        workspace_id: Optional[str] = None,
        replace_all: bool = False
    ) -> Dict[str, Any]:
        """
        Index a GitHub repository

        The stored map changes only when the whole run has succeeded (``map_store.write_map``).
        
        Args:
            project_name: Unique project identifier
            github_url: GitHub repository URL
            branch: Branch to index (default: main)
            auth_token: GitHub auth token for private repos; blank uses the one ``workspace_id``
                may use (``github_auth.resolve_github_token``)
            exclude_patterns: Additional patterns to exclude, stored with the project; None uses the ones
                stored with it (``repository_scan.is_excluded`` says what a pattern matches)
            replace_all: Parse every file again, not only the changed ones
            
        Returns:
            Indexing results with statistics
        """
        start_time = time.time()
        check_repository(github_url, branch)  # before anything is stored

        if not auth_token:
            auth_token = await resolve_github_token(workspace_id, github_url)

        logger.info(f"Starting GitHub indexing: {project_name} from {github_url}")
        project_id, excludes, stored_hashes, size_changed = await self._start_run(
            project_name, github_url, branch, exclude_patterns, workspace_id)
        replace_all = replace_all or size_changed

        try:
            scan = await self._read_repository(
                github_url, branch, auth_token, excludes=excludes,
                known_hashes={} if replace_all else stored_hashes,
                owner={"project_id": project_id, "workspace_id": workspace_id},
            )
            if replace_all and scan.paths and not scan.files:
                raise ValueError("None of the repository's code files could be read")

            # The slow calls come before the write, so its one transaction waits on nothing outside the
            # database. It runs in a thread, on its own session: a run cancelled meanwhile cannot cut it short.
            change = MapChange(
                project_id=project_id, files=scan.files, symbols=scan.symbols,
                vectors=await self._embed_symbols(scan.symbols),
                vector_size=self._wanted_embedding_dimension(), relationships=scan.relationships,
                gone_paths=sorted(set(stored_hashes) - scan.paths), total_files=scan.total_files,
                started_at=start_time, replace_all=replace_all,
            )
            symbol_count, link_count = await asyncio.to_thread(write_map, change)
            duration = time.time() - start_time
            logger.info(f"✅ Indexed {project_name}: {scan.total_files} files, {symbol_count} symbols, {link_count} relationships in {duration:.1f}s")
            return {
                "project_id": project_id,
                "project_name": project_name,
                "total_files": scan.total_files,
                "total_symbols": symbol_count,
                "duration_seconds": round(duration, 2),
                "status": "success"
            }
        except (Exception, asyncio.CancelledError) as e:
            self._mark_failed(project_id)
            logger.error(f"Failed to index {project_name}: {e!r}", exc_info=True)
            raise

    async def _start_run(
        self, project_name: str, github_url: str, branch: str,
        exclude_patterns: Optional[List[str]], workspace_id: Optional[str],
    ) -> Tuple[int, List[str], Dict[str, str], bool]:
        """Mark the project as being indexed, and store it first when it is new.

        Its id, the exclude patterns the run uses, the stored hash of each of its files, and whether the
        stored vectors have another size than the embeddings now have.
        """
        existing = self.db.execute(
            text("SELECT id, source_url, branch, exclude_patterns FROM codegraph_projects "
                 "WHERE name = :name AND workspace_id = :workspace_id"),
            {"name": project_name, "workspace_id": workspace_id}
        ).fetchone()
        if existing:
            excludes = await self._keep_settings(existing, github_url, branch, exclude_patterns)
            stored_hashes, size_changed = self._stored_map(existing.id)
            self.db.execute(
                text("UPDATE codegraph_projects SET status = 'indexing', updated_at = NOW() WHERE id = :id"),
                {"id": existing.id}
            )
            self.db.commit()
            return existing.id, excludes, stored_hashes, size_changed

        excludes = list(exclude_patterns or [])
        project_id = self.db.execute(
            text("""
                INSERT INTO codegraph_projects (name, source_type, source_url, branch, status, exclude_patterns, workspace_id)
                VALUES (:name, 'github', :url, :branch, 'indexing', CAST(:excludes AS text[]), :workspace_id)
                RETURNING id
            """),
            {"name": project_name, "url": github_url, "branch": branch, "excludes": excludes,
             "workspace_id": workspace_id}
        ).fetchone()[0]
        record_new(self.db, "codegraph_projects", id=project_id)
        self.db.commit()
        return project_id, excludes, {}, False

    def _stored_map(self, project_id: int) -> Tuple[Dict[str, str], bool]:
        """The stored hash of each of the project's files, and whether the stored vectors have another size
        than the embeddings now have: the write clears those, the ones of unchanged files too."""
        stored_hashes: Dict[str, str] = {}
        try:
            rows = self.db.execute(
                text("SELECT file_path, file_hash FROM codegraph_files WHERE project_id = :id"),
                {"id": project_id}
            ).fetchall()
            stored_hashes = {row.file_path: row.file_hash for row in rows}
            return stored_hashes, self._embedding_size_changed()
        except Exception:
            logger.exception("Could not read the stored map of project %s to compare with", project_id)
            return stored_hashes, False

    async def _keep_settings(
        self, project: Any, github_url: str, branch: str, exclude_patterns: Optional[List[str]],
    ) -> List[str]:
        """Store the repository and branch this run reads, which are the ones a push then re-indexes, and
        the exclude patterns, which it returns: the given ones, or the stored ones when the caller names none
        (a re-index, a push)."""
        stored = (public_source_url(project.source_url), project.branch or DEFAULT_BRANCH,
                  list(project.exclude_patterns or []))
        url, branch, excludes = wanted = (
            github_url, branch or stored[1], stored[2] if exclude_patterns is None else list(exclude_patterns))
        if wanted == stored:
            return excludes
        # ``changes_to`` locks the row, and would hold the event loop up for as long as a write goes on
        while not hold_off_writes(self.db, project.id):
            await asyncio.sleep(WRITE_POLL_SECONDS)
        with changes_to(self.db, "codegraph_projects", id=project.id):
            self.db.execute(
                text("UPDATE codegraph_projects SET source_url = :url, branch = :branch, "
                     "exclude_patterns = CAST(:excludes AS text[]) WHERE id = :id"),
                {"id": project.id, "url": url, "branch": branch, "excludes": excludes}
            )
        return excludes

    def _mark_failed(self, project_id: int) -> None:
        """Mark the project's run as failed, in a transaction of its own. Best-effort: the run's own error
        is the one its caller raises."""
        try:
            self.db.rollback()
            # Only while it is still this run's: a cancelled run's write goes on, and has the last word
            self.db.execute(
                text("UPDATE codegraph_projects SET status = 'failed', updated_at = NOW() "
                     "WHERE id = :id AND status = 'indexing'"),
                {"id": project_id}
            )
            self.db.commit()
        except Exception:  # noqa: BLE001 — logged; the caller raises what stopped the run
            logger.exception("Could not mark project %s as failed", project_id)

    async def _read_repository(
        self, github_url: str, branch: str, auth_token: Optional[str], *,
        excludes: List[str], known_hashes: Dict[str, str], owner: Dict[str, Any],
    ) -> RepositoryScan:
        """Clone the repository, read it in a thread, and remove the clone, whatever happened."""
        repo_path = await self._clone_github_repo(github_url, branch, auth_token)
        stopped = threading.Event()
        try:
            return await asyncio.to_thread(
                scan_repository, repo_path,
                extensions={ext for extensions in self.language_extensions.values() for ext in extensions},
                excludes=[*self.default_excludes, *excludes],
                parse_file=self._parse_file, known_hashes=known_hashes, owner=owner, stopped=stopped,
            )
        finally:
            stopped.set()  # first: a cancelled run's thread would go on reading files that are being removed
            await asyncio.to_thread(shutil.rmtree, repo_path, ignore_errors=True)

    async def _clone_github_repo(
        self,
        github_url: str,
        branch: str,
        auth_token: Optional[str]
    ) -> str:
        """Clone GitHub repository to temp directory (non-blocking).

        PRD-70 FIX-01: Validates URL (HTTPS + domain allowlist) and branch
        name before cloning to prevent command injection and SSRF.
        """
        # --- PRD-70 FIX-01: Validate URL and branch ---
        ok, err = validate_git_url(github_url)
        if not ok:
            raise ValueError(f"Invalid repository URL: {err}")

        if branch:
            ok, err = validate_branch(branch)
            if not ok:
                raise ValueError(f"Invalid branch name: {err}")

        temp_dir = tempfile.mkdtemp(prefix="codegraph_")
        abandoned = threading.Event()

        try:
            # Use auth URL for clone but keep it out of logs
            safe_url = github_url
            clone_url = github_url
            if auth_token:
                clone_url = inject_clone_token(github_url, auth_token, allowed_host=GITHUB_HOST)

            logger.info(f"Cloning {safe_url} (branch: {branch}) to {temp_dir}")

            # Build clone kwargs — GitPython passes branch to git CLI
            clone_kwargs = {"depth": 1}
            if branch:
                clone_kwargs["branch"] = branch

            # Run blocking git clone in thread pool to avoid blocking event loop
            await asyncio.to_thread(_clone_into, temp_dir, clone_url, clone_kwargs, abandoned)

            logger.info(f"Clone complete: {temp_dir}")
            return temp_dir

        except asyncio.CancelledError:
            abandoned.set()
            await asyncio.to_thread(shutil.rmtree, temp_dir, ignore_errors=True)
            raise
        except Exception as e:
            shutil.rmtree(temp_dir, ignore_errors=True)
            # git echoes the authed clone URL (https://<token>@github.com/…) in its
            # error text; redact the token before it reaches logs/callers.
            detail = str(e)
            if auth_token:
                detail = detail.replace(f"{auth_token}@", "***@").replace(auth_token, "***")
            raise ValueError(f"Failed to clone repository {safe_url}: {detail}")
    
    def _parse_file(self, file_path: str, repo_root: str) -> Optional[ParseResult]:
        """Parse a single file and extract symbols.

        Uses tree-sitter parser (14+ languages) when available,
        falls back to legacy Python AST / regex parsers.
        """
        try:
            content, file_hash = read_code_file(file_path)
            lines_of_code = len([line for line in content.split('\n') if line.strip()])

            extension = Path(file_path).suffix

            # Try tree-sitter first (PRD-62: 14+ language support)
            if self._treesitter_parser:
                lang_name = self._treesitter_parser.get_language_for_extension(extension)
                if lang_name:
                    ts_result = self._treesitter_parser.parse_file(file_path, content, repo_root)
                    if not ts_result.errors:
                        # Convert tree-sitter results to CodeSymbol/CodeRelationship
                        symbols = [
                            CodeSymbol(
                                symbol_type=s.symbol_type,
                                name=s.name,
                                qualified_name=f"{s.file_path}::{s.name}",
                                file_path=s.file_path,
                                line_number=s.line_number,
                                signature=s.signature,
                                docstring=s.docstring,
                                code_snippet=s.code_snippet,
                                metadata=s.metadata,
                            )
                            for s in ts_result.symbols
                        ]
                        relationships = [
                            CodeRelationship(
                                from_symbol=r.from_symbol,
                                to_symbol=r.to_symbol_name,
                                relationship_type=r.relationship_type,
                                metadata=r.metadata,
                            )
                            for r in ts_result.relationships
                        ]
                        return ParseResult(
                            symbols=symbols,
                            relationships=relationships,
                            file_hash=file_hash,
                            lines_of_code=lines_of_code,
                            language=ts_result.language,
                        )
                    else:
                        logger.debug(f"tree-sitter parse errors for {file_path}, falling back: {ts_result.errors}")

            # Fallback: legacy parsers (Python AST + regex TS/JS)
            language = self._detect_language(extension)

            if language == 'python':
                symbols, relationships = self._parse_python(content, file_path, repo_root)
            elif language in ['typescript', 'javascript']:
                symbols, relationships = self._parse_typescript_javascript(content, file_path, repo_root, language)
            else:
                return None

            return ParseResult(
                symbols=symbols,
                relationships=relationships,
                file_hash=file_hash,
                lines_of_code=lines_of_code,
                language=language
            )

        except Exception as e:
            logger.warning(f"Failed to parse {file_path}: {e}")
            return None
    
    def _detect_language(self, extension: str) -> Optional[str]:
        """Detect language from file extension"""
        for language, extensions in self.language_extensions.items():
            if extension in extensions:
                return language
        return None
    
    def _parse_python(self, content: str, file_path: str, repo_root: str) -> Tuple[List[CodeSymbol], List[CodeRelationship]]:
        """Parse Python file using AST - extract symbols AND relationships"""
        symbols = []
        relationships = []
        
        try:
            tree = ast.parse(content)
            rel_path = os.path.relpath(file_path, repo_root)
            
            # First pass: Extract all symbols
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    # Extract function
                    signature = self._get_function_signature(node)
                    docstring = ast.get_docstring(node)
                    code_snippet = ast.get_source_segment(content, node) or ""
                    
                    # Extract function calls within this function
                    calls = self._extract_function_calls(node)
                    
                    symbols.append(CodeSymbol(
                        symbol_type='function',
                        name=node.name,
                        qualified_name=f"{rel_path}::{node.name}",
                        file_path=rel_path,
                        line_number=node.lineno,
                        signature=signature,
                        docstring=docstring,
                        code_snippet=code_snippet[:5000],  # Limit snippet size (increased for full functions)
                        metadata={
                            'args': [arg.arg for arg in node.args.args],
                            'decorators': [d.id if isinstance(d, ast.Name) else str(d) for d in node.decorator_list],
                            'calls': calls  # Track what this function calls
                        }
                    ))
                    
                    # Create 'calls' relationships
                    for called_func in calls:
                        relationships.append(CodeRelationship(
                            from_symbol=f"{rel_path}::{node.name}",
                            to_symbol=called_func,
                            relationship_type='calls',
                            metadata={'line': node.lineno}
                        ))
                
                elif isinstance(node, ast.ClassDef):
                    # Extract class
                    docstring = ast.get_docstring(node)
                    code_snippet = ast.get_source_segment(content, node) or ""
                    
                    # Get base classes
                    bases = [base.id if isinstance(base, ast.Name) else str(base) for base in node.bases]
                    
                    symbols.append(CodeSymbol(
                        symbol_type='class',
                        name=node.name,
                        qualified_name=f"{rel_path}::{node.name}",
                        file_path=rel_path,
                        line_number=node.lineno,
                        signature=f"class {node.name}({', '.join(bases)})",
                        docstring=docstring,
                        code_snippet=code_snippet[:5000],  # Increased for full class definitions
                        metadata={
                            'bases': bases,
                            'methods': [m.name for m in node.body if isinstance(m, ast.FunctionDef)]
                        }
                    ))
                    
                    # Create 'extends' relationships for base classes
                    for base in bases:
                        if base and base != 'object':
                            relationships.append(CodeRelationship(
                                from_symbol=f"{rel_path}::{node.name}",
                                to_symbol=base,
                                relationship_type='extends',
                                metadata={'line': node.lineno}
                            ))
                
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    # Extract imports
                    imports = self._extract_imports(node)
                    for imported in imports:
                        relationships.append(CodeRelationship(
                            from_symbol=rel_path,
                            to_symbol=imported,
                            relationship_type='imports',
                            metadata={'line': node.lineno}
                        ))
        
        except Exception as e:
            logger.warning(f"Failed to parse Python AST: {e}")
        
        return symbols, relationships
    
    def _extract_function_calls(self, function_node: ast.FunctionDef) -> List[str]:
        """Extract all function calls within a function"""
        calls = []
        for node in ast.walk(function_node):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    calls.append(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    # Handle method calls like obj.method()
                    calls.append(node.func.attr)
        return list(set(calls))  # Remove duplicates
    
    def _extract_imports(self, node: ast.AST) -> List[str]:
        """Extract imported modules/functions"""
        imports = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ''
            for alias in node.names:
                imports.append(f"{module}.{alias.name}" if module else alias.name)
        return imports
    
    def _get_function_signature(self, node: ast.FunctionDef) -> str:
        """Generate function signature from AST node"""
        args = []
        for arg in node.args.args:
            arg_str = arg.arg
            if arg.annotation:
                arg_str += f": {ast.unparse(arg.annotation)}"
            args.append(arg_str)
        
        return_annotation = ""
        if node.returns:
            return_annotation = f" -> {ast.unparse(node.returns)}"
        
        return f"def {node.name}({', '.join(args)}){return_annotation}"
    
    def _parse_typescript_javascript(
        self,
        content: str,
        file_path: str,
        repo_root: str,
        language: str
    ) -> Tuple[List[CodeSymbol], List[CodeRelationship]]:
        """Parse TypeScript/JavaScript using regex (simplified for MVP)"""
        symbols = []
        relationships = []
        rel_path = os.path.relpath(file_path, repo_root)
        
        # Regex patterns for functions and classes
        function_pattern = r'(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\((.*?)\)'
        class_pattern = r'(?:export\s+)?class\s+(\w+)(?:\s+extends\s+(\w+))?'
        const_function_pattern = r'(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s*)?\((.*?)\)\s*=>'
        
        lines = content.split('\n')
        
        # Extract functions
        for i, line in enumerate(lines, 1):
            # Regular functions
            match = re.search(function_pattern, line)
            if match:
                name, params = match.groups()
                symbols.append(CodeSymbol(
                    symbol_type='function',
                    name=name,
                    qualified_name=f"{rel_path}::{name}",
                    file_path=rel_path,
                    line_number=i,
                    signature=f"function {name}({params})",
                    docstring=None,
                    code_snippet=line[:500],
                    metadata={'language': language}
                ))
            
            # Arrow functions
            match = re.search(const_function_pattern, line)
            if match:
                name, params = match.groups()
                symbols.append(CodeSymbol(
                    symbol_type='function',
                    name=name,
                    qualified_name=f"{rel_path}::{name}",
                    file_path=rel_path,
                    line_number=i,
                    signature=f"const {name} = ({params}) =>",
                    docstring=None,
                    code_snippet=line[:500],
                    metadata={'language': language, 'arrow_function': True}
                ))
            
            # Classes
            match = re.search(class_pattern, line)
            if match:
                name, base = match.groups()
                signature = f"class {name}" + (f" extends {base}" if base else "")
                symbols.append(CodeSymbol(
                    symbol_type='class',
                    name=name,
                    qualified_name=f"{rel_path}::{name}",
                    file_path=rel_path,
                    line_number=i,
                    signature=signature,
                    docstring=None,
                    code_snippet=line[:500],
                    metadata={'language': language, 'extends': base}
                ))
                
                # Create 'extends' relationship if base class exists
                if base:
                    relationships.append(CodeRelationship(
                        from_symbol=f"{rel_path}::{name}",
                        to_symbol=base,
                        relationship_type='extends',
                        metadata={'line': i}
                    ))
            
            # Extract imports (simplified)
            import_match = re.search(r'import\s+.*?\s+from\s+[\'"](.+?)[\'"]', line)
            if import_match:
                imported_module = import_match.group(1)
                relationships.append(CodeRelationship(
                    from_symbol=rel_path,
                    to_symbol=imported_module,
                    relationship_type='imports',
                    metadata={'line': i}
                ))
        
        return symbols, relationships
    
    def _wanted_embedding_dimension(self) -> int:
        """The size the code index's embedding column must have.

        The stored ``embeddings.dimensions`` setting (PRD-197 S2: the canonical key), else the
        embedding manager's. With Bedrock, always the manager's: its vectors' real length, which
        follows ``VECTOR_STORE_DIMENSIONS`` and the model and never the stored setting, so a
        seeded 2048 cannot make a column its 1,024 vectors do not fit (PRD-278 Wave 5). The same for
        your own model server, whose vectors are its declared OWN_MODEL_EMBEDDING_DIMENSION (PRD-285 §5.10).
        """
        from core.llm.embedding_manager import SIZE_FROM_ENVIRONMENT, configured_provider, get_system_setting

        dimension_str = None if configured_provider() in SIZE_FROM_ENVIRONMENT else get_system_setting("dimensions")
        if not dimension_str:
            current_dim = self.embedding_manager.get_dimension()
            logger.info(f"Code index embedding size from the embedding manager: {current_dim}")
            return current_dim
        logger.info(f"Read embedding dimension from database settings: {dimension_str}")
        try:
            return int(dimension_str)
        except ValueError:
            logger.warning("The embeddings 'dimensions' setting is not a number: using the embedding manager's size")
            return self.embedding_manager.get_dimension()

    def _embedding_size_changed(self) -> bool:
        """Whether the stored vectors have another size than this install's embeddings now have. The stored
        setting can name a size that the provider does not use, so either counts as unchanged."""
        stored = embedding_column_size(self.db)
        return stored is not None and stored not in (
            self._wanted_embedding_dimension(), self.embedding_manager.get_dimension())

    async def _embed_symbols(self, symbols: List[Dict[str, Any]]) -> List[array]:
        """An embedding for each symbol, in order. Raises when any cannot be made: a map without its
        embeddings would take the place of one that has them."""
        vectors: List[array] = []
        for start in range(0, len(symbols), EMBEDDING_BATCH):
            batch = symbols[start:start + EMBEDDING_BATCH]
            logger.info(f"[CodeGraph] Embedding symbols {start + 1}-{start + len(batch)} of {len(symbols)}...")
            texts = [self._embedding_text(symbol) for symbol in batch]
            found = await self.embedding_manager.generate_embeddings_batch(texts, max_concurrent=10)
            if len(found) != len(batch):
                raise ValueError(f"{len(found)} embeddings came back for {len(batch)} symbols")
            vectors.extend(array("f", vector) for vector in found)  # pgvector keeps 4-byte floats too
        return vectors

    @staticmethod
    def _embedding_text(symbol: Dict[str, Any]) -> str:
        """The text a symbol is embedded as."""
        parts = [f"Symbol: {symbol['name']}", f"Type: {symbol['symbol_type']}", f"Signature: {symbol['signature']}"]
        if symbol['docstring']:
            parts.append(f"Documentation: {symbol['docstring']}")
        parts.append(f"Code: {symbol['code_snippet'][:500]}")
        return "\n".join(parts)

    async def search_symbols(
        self,
        project_name: str,
        query: str,
        symbol_type: Optional[str] = None,
        limit: int = 10,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search for code symbols by name (fuzzy matching)
        """
        start_time = time.time()
        
        # Get project ID
        project = self.db.execute(
            text("SELECT id FROM codegraph_projects WHERE name = :name AND workspace_id = :workspace_id"),
            {"name": project_name, "workspace_id": workspace_id}
        ).fetchone()
        
        if not project:
            raise ValueError(f"Project '{project_name}' not found")
        
        project_id = project.id
        
        # Build search query
        # Use two separate fully-parameterized queries to avoid f-string SQL interpolation
        if symbol_type:
            search_query = text("""
                SELECT
                    id,
                    symbol_type,
                    name,
                    qualified_name,
                    file_path,
                    line_number,
                    signature,
                    docstring,
                    code_snippet
                FROM codegraph_symbols
                WHERE project_id = :project_id
                    AND symbol_type = :symbol_type
                    AND (
                        name ILIKE :query
                        OR qualified_name ILIKE :query
                        OR signature ILIKE :query
                    )
                ORDER BY
                    CASE
                        WHEN name = :exact_query THEN 1
                        WHEN name ILIKE :starts_with THEN 2
                        ELSE 3
                    END,
                    name
                LIMIT :limit
            """)
        else:
            search_query = text("""
                SELECT
                    id,
                    symbol_type,
                    name,
                    qualified_name,
                    file_path,
                    line_number,
                    signature,
                    docstring,
                    code_snippet
                FROM codegraph_symbols
                WHERE project_id = :project_id
                    AND (
                        name ILIKE :query
                        OR qualified_name ILIKE :query
                        OR signature ILIKE :query
                    )
                ORDER BY
                    CASE
                        WHEN name = :exact_query THEN 1
                        WHEN name ILIKE :starts_with THEN 2
                        ELSE 3
                    END,
                    name
                LIMIT :limit
            """)
        
        params = {
            "project_id": project_id,
            "query": f"%{query}%",
            "exact_query": query,
            "starts_with": f"{query}%",
            "limit": limit
        }
        
        if symbol_type:
            params["symbol_type"] = symbol_type
        
        results = self.db.execute(search_query, params).fetchall()
        
        # Format results
        symbols = []
        for row in results:
            symbols.append({
                "id": row.id,
                "symbol_type": row.symbol_type,
                "name": row.name,
                "qualified_name": row.qualified_name,
                "file_path": row.file_path,
                "line_number": row.line_number,
                "signature": row.signature,
                "docstring": row.docstring,
                "code_snippet": row.code_snippet
            })
        
        execution_time = (time.time() - start_time) * 1000
        
        # Log query (best-effort; never fails the search)
        self._log_query(project_id, "symbol", query, len(symbols), execution_time, workspace_id)

        return {
            "project": project_name,
            "query": query,
            "count": len(symbols),
            "results": symbols,
            "execution_time_ms": round(execution_time, 2)
        }
    
    async def semantic_search(
        self,
        project_name: str,
        query: str,
        limit: int = 10,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """The symbols of one project whose meaning is nearest to the query, ranked exactly."""
        start_time = time.time()
        
        # Get project ID
        project = self.db.execute(
            text("SELECT id FROM codegraph_projects WHERE name = :name AND workspace_id = :workspace_id"),
            {"name": project_name, "workspace_id": workspace_id}
        ).fetchone()
        
        if not project:
            raise ValueError(f"Project '{project_name}' not found")
        
        project_id = project.id
        
        # Generate query embedding
        query_embedding = await self.embedding_manager.generate_embedding(query)
        
        # Validate embedding values are numeric and build safe string for parameterized query
        embedding_str = '[' + ','.join(str(float(v)) for v in query_embedding) + ']'

        results = self.db.execute(
            _NEAREST_SYMBOLS,
            {"project_id": project_id, "limit": limit, "embedding": embedding_str}
        ).fetchall()
        
        # Format results
        symbols = []
        for row in results:
            symbols.append({
                "id": row.id,
                "symbol_type": row.symbol_type,
                "name": row.name,
                "qualified_name": row.qualified_name,
                "file_path": row.file_path,
                "line_number": row.line_number,
                "signature": row.signature,
                "docstring": row.docstring,
                "code_snippet": row.code_snippet,
                "similarity": float(row.similarity)
            })
        
        execution_time = (time.time() - start_time) * 1000
        
        # Format as prompt block for LLMs
        prompt_block = self._format_prompt_block(symbols, query)
        
        # Log query (best-effort; never fails the search)
        self._log_query(project_id, "semantic", query, len(symbols), execution_time, workspace_id)

        logger.info(f"✅ Retrieved {len(symbols)} symbols with SQL fallback")
        
        return {
            "project": project_name,
            "query": query,
            "count": len(symbols),
            "results": symbols,
            "prompt_block": prompt_block,
            "execution_time_ms": round(execution_time, 2)
        }

    def _log_query(
        self,
        project_id: Any,
        query_type: str,
        query_text: str,
        results_count: int,
        duration_ms: float,
        workspace_id: Optional[str],
    ) -> None:
        """Best-effort query-log write (``query_log.log_query``); none in a check-in."""
        log_query(self.db, project_id, query_type, query_text, results_count, duration_ms, workspace_id)

    def _format_prompt_block(self, symbols: List[Dict], query: str) -> str:
        """Format search results as prompt block for LLM"""
        parts = [f"# CodeGraph Search Results\n\nQuery: {query}\n\n"]
        
        for i, symbol in enumerate(symbols, 1):
            parts.append(f"## Result {i}: {symbol['name']} ({symbol['symbol_type']})")
            parts.append(f"File: {symbol['file_path']}:{symbol['line_number']}")
            parts.append(f"Signature: {symbol['signature']}")
            
            if symbol.get('similarity'):
                parts.append(f"Relevance: {symbol['similarity']:.1%}")
            
            if symbol.get('docstring'):
                parts.append(f"\nDocumentation:\n{symbol['docstring']}")
            
            parts.append(f"\nCode:\n```\n{symbol['code_snippet']}\n```\n")
            parts.append("---\n")
        
        return "\n".join(parts)
    
    def list_projects(self, workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List all indexed projects for a workspace"""
        # Build query specific to workspace
        sql = """
            SELECT
                id,
                name,
                source_type,
                source_url,
                branch,
                language,
                total_files,
                total_symbols,
                total_relationships,
                last_indexed,
                index_duration_seconds,
                status,
                auto_reindex,
                created_at
            FROM codegraph_projects
            WHERE workspace_id = :workspace_id
            ORDER BY last_indexed DESC NULLS LAST
        """
        
        results = self.db.execute(text(sql), {"workspace_id": workspace_id}).fetchall()
        
        projects = []
        for row in results:
            projects.append({
                "id": row.id,
                "name": row.name,
                "source_type": row.source_type,
                "source_url": public_source_url(row.source_url),
                "branch": row.branch,
                "language": row.language,
                "total_files": row.total_files,
                "total_symbols": row.total_symbols,
                "total_relationships": row.total_relationships,
                "last_indexed": row.last_indexed.isoformat() if row.last_indexed else None,
                "index_duration_seconds": row.index_duration_seconds,
                "status": row.status,
                "auto_reindex": row.auto_reindex,
                "created_at": row.created_at.isoformat() if row.created_at else None
            })
        
        return projects
    
    def set_auto_reindex(
        self, project_id: int, enabled: bool, workspace_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Turn a project's push-driven auto-reindex on or off (PRD-183 S4, F022).

        The GitHub push webhook (``api/codegraph.py`` ``/webhook/github``) only
        reindexes projects whose ``auto_reindex`` is True, but nothing could
        ever set that flag — so the webhook was dead. This is the missing
        setter. The UPDATE is guarded by BOTH the project id and the workspace
        id, so an agent can never flip another tenant's project.
        """
        with changes_to(self.db, "codegraph_projects", id=project_id):
            result = self.db.execute(
                text(
                    "UPDATE codegraph_projects "
                    "SET auto_reindex = :val, updated_at = NOW() "
                    "WHERE id = :id AND workspace_id = :ws"
                ),
                {"val": bool(enabled), "id": project_id, "ws": workspace_id},
            )
        self.db.commit()
        if getattr(result, "rowcount", 0) == 0:
            return {
                "success": False,
                "error": f"Project {project_id} not found in this workspace",
            }
        return {"success": True, "project_id": project_id, "auto_reindex": bool(enabled)}

    def delete_project(self, project_id: int, workspace_id: Optional[str] = None) -> Dict[str, Any]:
        """Delete a project and all associated data"""
        
        # Build query with workspace isolation if provided
        check_sql = "SELECT name, total_files, total_symbols FROM codegraph_projects WHERE id = :id"
        params = {"id": project_id}
        
        if workspace_id:
            check_sql += " AND workspace_id = :workspace_id"
            params["workspace_id"] = workspace_id
            
        # Get project stats before deletion
        project = self.db.execute(
            text(check_sql),
            params
        ).fetchone()
        
        if not project:
            raise ValueError(f"Project {project_id} not found")
        
        # Delete project (cascades to symbols, relationships, files, logs)
        with changes_to(self.db, "codegraph_projects", id=project_id):
            self.db.execute(
                text("DELETE FROM codegraph_projects WHERE id = :id"),
                {"id": project_id}
            )
        self.db.commit()
        
        return {
            "message": "Project deleted successfully",
            "project_name": project.name,
            "files_removed": project.total_files,
            "symbols_removed": project.total_symbols
        }
    
    async def get_call_graph(
        self,
        project_name: str,
        symbol: str,
        depth: int = 1,
        direction: str = "outgoing",
        workspace_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate call graph for a symbol showing function calls and dependencies
        
        Args:
            project_name: Name of the project
            symbol: Qualified symbol name (e.g., "module.py::method"), or a short name; the answer's
                ``root_symbol`` is the qualified name it stands for
            depth: How many levels to traverse (1-5)
            direction: 'outgoing' (calls made), 'incoming' (callers), 'both'
        """
        # Get project ID
        project = self.db.execute(
            text("SELECT id FROM codegraph_projects WHERE name = :name AND workspace_id = :workspace_id"),
            {"name": project_name, "workspace_id": workspace_id}
        ).fetchone()
        
        if not project:
            raise ValueError(f"Project '{project_name}' not found")
        
        project_id = project.id
        
        # BFS to build call graph
        visited = set()
        nodes = []
        edges = []
        queue = [(symbol, 0)]  # (symbol, level)
        
        while queue:
            current_symbol, level = queue.pop(0)
            
            if current_symbol in visited or level > depth:
                continue
            
            symbol_info = self._find_symbol(project_id, current_symbol)
            # The root may have been asked for by its short name: nodes and edges use the qualified one
            if not symbol_info or symbol_info.qualified_name in visited:
                continue
            visited.add(symbol_info.qualified_name)
            
            nodes.append({
                "id": str(symbol_info.id),
                "symbol": symbol_info.qualified_name,
                "name": symbol_info.name,
                "type": symbol_info.symbol_type,
                "file": symbol_info.file_path,
                "line": symbol_info.line_number,
                "level": level
            })
            
            for edge, neighbour in self._edges_of(symbol_info, direction):
                edges.append(edge)
                if level < depth:
                    queue.append((neighbour, level + 1))
        
        return {
            "project": project_name,
            "root_symbol": nodes[0]["symbol"] if nodes else symbol,
            "depth": depth,
            "direction": direction,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges
        }

    def _find_symbol(self, project_id: int, symbol: str) -> Any:
        """The symbol with this qualified name, else one with this name (a person may type just
        "AgentFactory" and not "path::AgentFactory"), or None."""
        found = self.db.execute(
            text("""
                SELECT id, symbol_type, name, qualified_name, file_path, line_number
                FROM codegraph_symbols
                WHERE project_id = :project_id AND qualified_name = :symbol
                LIMIT 1
            """),
            {"project_id": project_id, "symbol": symbol}
        ).fetchone()
        return found or self.db.execute(
            text("""
                SELECT id, symbol_type, name, qualified_name, file_path, line_number
                FROM codegraph_symbols
                WHERE project_id = :project_id AND name = :symbol
                LIMIT 1
            """),
            {"project_id": project_id, "symbol": symbol}
        ).fetchone()

    def _edges_of(self, symbol: Any, direction: str) -> List[Tuple[Dict[str, Any], str]]:
        """The symbol's edges in ``direction``, each with the qualified name at its other end."""
        edges: List[Tuple[Dict[str, Any], str]] = []
        if direction in ["outgoing", "both"]:
            called = self.db.execute(
                text("""
                    SELECT s.qualified_name, r.relationship_type
                    FROM codegraph_relationships r
                    JOIN codegraph_symbols s ON r.to_symbol_id = s.id
                    WHERE r.from_symbol_id = :symbol_id
                      AND r.relationship_type IN ('calls', 'imports', 'extends')
                """),
                {"symbol_id": symbol.id}
            ).fetchall()
            edges += [({"from": symbol.qualified_name, "to": rel.qualified_name, "type": rel.relationship_type},
                       rel.qualified_name) for rel in called]
        if direction in ["incoming", "both"]:
            callers = self.db.execute(
                text("""
                    SELECT s.qualified_name, r.relationship_type
                    FROM codegraph_relationships r
                    JOIN codegraph_symbols s ON r.from_symbol_id = s.id
                    WHERE r.to_symbol_id = :symbol_id
                      AND r.relationship_type IN ('calls', 'imports', 'extends')
                """),
                {"symbol_id": symbol.id}
            ).fetchall()
            edges += [({"from": rel.qualified_name, "to": symbol.qualified_name, "type": rel.relationship_type},
                       rel.qualified_name) for rel in callers]
        return edges

    # ── PRD-62: Architecture Analysis (US-007) ────────────────────────

    async def analyze_architecture(
        self,
        project_id: int,
        workspace_id: Optional[str] = None,
        focus_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get high-level architecture overview: modules, key symbols, dependency patterns.

        Args:
            project_id: Project to analyze
            workspace_id: Workspace for isolation
            focus_path: Optional directory prefix to focus on
        """
        # Verify project exists
        project = self.db.execute(
            text("SELECT id, name FROM codegraph_projects WHERE id = :id AND workspace_id = :wid"),
            {"id": project_id, "wid": workspace_id}
        ).fetchone()
        if not project:
            raise ValueError(f"Project {project_id} not found")

        # Fetch symbols (optionally filtered by path)
        if focus_path:
            symbols = self.db.execute(
                text("""
                    SELECT id, name, qualified_name, symbol_type, file_path, line_number
                    FROM codegraph_symbols
                    WHERE project_id = :pid AND workspace_id = :wid AND file_path LIKE :fp
                """),
                {"pid": project_id, "wid": workspace_id, "fp": f"{focus_path}%"}
            ).fetchall()
        else:
            symbols = self.db.execute(
                text("""
                    SELECT id, name, qualified_name, symbol_type, file_path, line_number
                    FROM codegraph_symbols
                    WHERE project_id = :pid AND workspace_id = :wid
                """),
                {"pid": project_id, "wid": workspace_id}
            ).fetchall()

        # Fetch relationships
        relationships = self.db.execute(
            text("""
                SELECT r.from_symbol_id, r.to_symbol_id, r.relationship_type
                FROM codegraph_relationships r
                WHERE r.project_id = :pid AND r.workspace_id = :wid
                AND r.relationship_type != 'external_reference'
            """),
            {"pid": project_id, "wid": workspace_id}
        ).fetchall()

        # Group symbols by file
        files_map: Dict[str, List[Dict]] = {}
        symbol_type_counts: Dict[str, int] = {}
        for s in symbols:
            fp = s.file_path
            if fp not in files_map:
                files_map[fp] = []
            files_map[fp].append({
                "id": s.id, "name": s.name, "type": s.symbol_type, "line": s.line_number
            })
            symbol_type_counts[s.symbol_type] = symbol_type_counts.get(s.symbol_type, 0) + 1

        # Relationship type counts
        rel_type_counts: Dict[str, int] = {}
        incoming_counts: Dict[int, int] = {}
        for r in relationships:
            rel_type_counts[r.relationship_type] = rel_type_counts.get(r.relationship_type, 0) + 1
            if r.to_symbol_id:
                incoming_counts[r.to_symbol_id] = incoming_counts.get(r.to_symbol_id, 0) + 1

        # Top referenced symbols (by incoming relationship count)
        symbol_id_map = {s.id: s for s in symbols}
        top_referenced = sorted(incoming_counts.items(), key=lambda x: x[1], reverse=True)[:20]
        top_symbols = []
        for sym_id, count in top_referenced:
            s = symbol_id_map.get(sym_id)
            if s:
                top_symbols.append({
                    "name": s.name, "qualified_name": s.qualified_name,
                    "type": s.symbol_type, "file": s.file_path,
                    "incoming_references": count,
                })

        return {
            "project_id": project_id,
            "project_name": project.name,
            "total_symbols": len(symbols),
            "total_relationships": len(relationships),
            "total_files": len(files_map),
            "symbol_type_counts": symbol_type_counts,
            "relationship_type_counts": rel_type_counts,
            "top_referenced_symbols": top_symbols,
            **architecture_files(files_map),
        }

    async def find_dependencies(
        self,
        project_id: int,
        symbol_name: str,
        direction: str = 'both',
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Find all symbols that depend on a given symbol, or that it depends on.

        Args:
            project_id: Project to search
            symbol_name: Symbol name (simple or qualified)
            direction: 'dependents', 'dependencies', or 'both'
            workspace_id: Workspace for isolation
        """
        # Find the target symbol(s)
        target_symbols = self.db.execute(
            text("""
                SELECT id, name, qualified_name, file_path, symbol_type
                FROM codegraph_symbols
                WHERE project_id = :pid AND workspace_id = :wid
                AND (name = :name OR qualified_name = :name)
            """),
            {"pid": project_id, "wid": workspace_id, "name": symbol_name}
        ).fetchall()

        if not target_symbols:
            return {
                "symbol": symbol_name, "direction": direction,
                "dependents": [], "dependencies": [], "error": "Symbol not found"
            }

        target_ids = [s.id for s in target_symbols]
        dependents = []
        dependencies = []

        if direction in ('dependents', 'both'):
            # Symbols that reference target (incoming edges)
            for tid in target_ids:
                rows = self.db.execute(
                    text("""
                        SELECT DISTINCT s.name, s.qualified_name, s.file_path, s.symbol_type, r.relationship_type
                        FROM codegraph_relationships r
                        JOIN codegraph_symbols s ON s.id = r.from_symbol_id
                        WHERE r.to_symbol_id = :tid AND r.project_id = :pid
                        AND r.relationship_type != 'external_reference'
                    """),
                    {"tid": tid, "pid": project_id}
                ).fetchall()
                for row in rows:
                    dependents.append({
                        "name": row.name, "qualified_name": row.qualified_name,
                        "file": row.file_path, "type": row.symbol_type,
                        "relationship": row.relationship_type,
                    })

        if direction in ('dependencies', 'both'):
            # Symbols that target depends on (outgoing edges)
            for tid in target_ids:
                rows = self.db.execute(
                    text("""
                        SELECT DISTINCT s.name, s.qualified_name, s.file_path, s.symbol_type, r.relationship_type
                        FROM codegraph_relationships r
                        JOIN codegraph_symbols s ON s.id = r.to_symbol_id
                        WHERE r.from_symbol_id = :tid AND r.project_id = :pid
                        AND r.relationship_type != 'external_reference'
                    """),
                    {"tid": tid, "pid": project_id}
                ).fetchall()
                for row in rows:
                    dependencies.append({
                        "name": row.name, "qualified_name": row.qualified_name,
                        "file": row.file_path, "type": row.symbol_type,
                        "relationship": row.relationship_type,
                    })

        return {
            "symbol": symbol_name,
            "direction": direction,
            "dependents": dependents,
            "dependencies": dependencies,
            "dependents_count": len(dependents),
            "dependencies_count": len(dependencies),
        }
