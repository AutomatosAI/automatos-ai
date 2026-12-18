"""
SkillLoader Service - PRD-22 Core Implementation
================================================

This service implements Git-backed skill loading with progressive disclosure.

Key Features:
- Clone and manage Git repositories containing skills
- Progressive 3-level loading (metadata → core → resources)
- In-memory caching with LRU eviction
- SKILL.md parsing (YAML frontmatter + Markdown body)
- Version tracking and rollback
- Security validation

Author: Automatos AI Team
Date: October 29, 2025
"""

import os
import re
import yaml
import json
import logging
import subprocess
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from functools import lru_cache
from collections import OrderedDict

from core.builtin_skills import builtin_skill_paths, read_seed
from core.security.git_sanitizer import (
    validate_git_url as _secure_validate_git_url,
    validate_branch as _secure_validate_branch,
    validate_source_name as _secure_validate_source_name,
    validate_commit_sha as _secure_validate_commit_sha,
    validate_skill_path as _secure_validate_skill_path,
    build_git_clone_cmd,
)

from sqlalchemy.orm import Session
from sqlalchemy import and_

# Import models exclusively from database.models (single source of truth)
from core.models import (
    Skill, SkillFile, SkillSource, SkillVersion, SkillAuditLog
)

logger = logging.getLogger(__name__)


# ============================================================================
# Configuration
# ============================================================================

class SkillLoaderConfig:
    """Configuration for SkillLoader"""
    
    # Base directory for skill cache
    SKILLS_BASE_DIR = os.path.expanduser("~/.automatos/skills/")
    
    # Git operation timeouts
    GIT_CLONE_TIMEOUT = 300  # 5 minutes
    GIT_PULL_TIMEOUT = 120   # 2 minutes
    
    # Cache settings
    METADATA_CACHE_SIZE = 1000    # Level 1 cache size
    CORE_CACHE_SIZE = 100         # Level 2 cache size
    RESOURCE_CACHE_SIZE = 50      # Level 3 LRU cache size
    
    # Git URL whitelist (security)
    ALLOWED_GIT_DOMAINS = [
        "github.com",
        "gitlab.com",
        "bitbucket.org",
        # Add your organization's Git servers here
    ]
    
    # Validation patterns
    DANGEROUS_PATTERNS = [
        r"__import__\s*\(",
        r"eval\s*\(",
        r"exec\s*\(",
        r"compile\s*\(",
        r"system\s*\(",
        r"popen\s*\(",
        r"rm\s+-rf",
        r"DROP\s+TABLE",
    ]
    
    # Token estimation (rough approximation: 1 token ≈ 4 characters)
    CHARS_PER_TOKEN = 4


# ============================================================================
# Utility Functions
# ============================================================================

def estimate_tokens(text: str) -> int:
    """Estimate token count for text"""
    return len(text) // SkillLoaderConfig.CHARS_PER_TOKEN


def validate_git_url(git_url: str) -> Tuple[bool, Optional[str]]:
    """Validate Git URL — delegates to centralized git_sanitizer (PRD-70 FIX-01)."""
    return _secure_validate_git_url(git_url, SkillLoaderConfig.ALLOWED_GIT_DOMAINS)


def scan_for_dangerous_patterns(content: str) -> Tuple[bool, List[str]]:
    """
    Scan content for dangerous code patterns.

    PRD-71: Delegates to the full 42-pattern scanner from plugin_security_scanner.
    Falls back to the original 8-pattern list if the import fails.

    Returns:
        (is_safe, list_of_matches)
    """
    try:
        from core.services.plugin_security_scanner import quick_scan
        findings = quick_scan(content, filename="SKILL.md")
        if findings:
            matches = [f.description for f in findings]
            return False, matches
        return True, []
    except ImportError:
        # Fallback: original 8 patterns
        matches = []
        for pattern in SkillLoaderConfig.DANGEROUS_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                matches.append(pattern)
        return len(matches) == 0, matches


def parse_yaml_frontmatter(content: str) -> Tuple[Optional[Dict], str]:
    """
    Extract YAML frontmatter and markdown body from SKILL.md.
    
    Expected format:
    ---
    name: skill-name
    description: Skill description
    version: 1.0.0
    ---
    
    # Markdown content here
    
    Returns:
        (yaml_dict, markdown_body)
    """
    # Match YAML frontmatter between --- markers
    pattern = r'^---\s*\n(.*?)\n---\s*\n(.*)$'
    match = re.match(pattern, content, re.DOTALL)
    
    if not match:
        logger.warning("No YAML frontmatter found in SKILL.md")
        return None, content
    
    yaml_str = match.group(1)
    markdown_body = match.group(2)
    
    try:
        yaml_data = yaml.safe_load(yaml_str)
        return yaml_data, markdown_body
    except yaml.YAMLError as e:
        logger.error(f"Failed to parse YAML frontmatter: {e}")
        return None, markdown_body


def extract_repo_name(git_url: str) -> str:
    """Extract repository name from Git URL"""
    # Handle various Git URL formats
    # https://github.com/anthropics/skills.git -> skills
    # git@github.com:anthropics/skills.git -> skills
    
    name = git_url.rstrip('/').split('/')[-1]
    if name.endswith('.git'):
        name = name[:-4]
    return name


# ============================================================================
# LRU Cache for Resource Loading (Level 3)
# ============================================================================

class LRUCache:
    """Simple LRU cache implementation"""
    
    def __init__(self, max_size: int):
        self.cache = OrderedDict()
        self.max_size = max_size
    
    def get(self, key: str) -> Optional[Any]:
        """Get value and move to end (most recent)"""
        if key not in self.cache:
            return None
        
        self.cache.move_to_end(key)
        return self.cache[key]
    
    def put(self, key: str, value: Any):
        """Put value and evict oldest if needed"""
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            if len(self.cache) >= self.max_size:
                # Remove oldest (first item)
                self.cache.popitem(last=False)
        
        self.cache[key] = value
    
    def delete_prefix(self, prefix: str) -> None:
        """Remove all cached items whose key starts with prefix"""
        for key in [k for k in self.cache if isinstance(k, str) and k.startswith(prefix)]:
            self.cache.pop(key, None)

    def clear(self):
        """Clear all cached items"""
        self.cache.clear()


def _resolve_and_validate_source_name(
    git_url: str, source_name: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Generate a source name from the URL when one wasn't given, then validate it.

    Returns (source_name, None) on success, or (None, error_message) on failure.

    CodeQL py/path-injection, py/command-line-injection: source_name becomes
    a directory name (SKILLS_BASE_DIR/source_name) that is then passed to
    `git -C <dir>` for every clone/pull/checkout/rev-parse.
    """
    if not source_name:
        repo_name = extract_repo_name(git_url)
        source_name = f"git-{repo_name}"

    is_valid, error_msg = _secure_validate_source_name(source_name)
    if not is_valid:
        return None, error_msg
    return source_name, None


# ============================================================================
# Main SkillLoader Class
# ============================================================================

class SkillLoader:
    """
    SkillLoader - Core service for Git-backed skill management.
    
    Implements:
    - Git repository cloning and updating
    - Progressive 3-level skill loading
    - In-memory caching
    - Skill indexing and validation
    - Version tracking
    """
    
    def __init__(self, db_session: Optional[Session] = None):
        """Initialize SkillLoader"""
        self.db = db_session
        
        # Create base directory
        os.makedirs(SkillLoaderConfig.SKILLS_BASE_DIR, exist_ok=True)
        
        # Initialize caches (keyed by skill.id to prevent cross-workspace collisions)
        self.metadata_cache: Dict[int, Dict[str, Any]] = {}  # Level 1: {skill_id: metadata}
        self.core_content_cache: Dict[int, str] = {}  # Level 2: {skill_id: core_content}
        self.resource_cache = LRUCache(SkillLoaderConfig.RESOURCE_CACHE_SIZE)  # Level 3: LRU {f"{skill_id}:{path}": content}
        
        logger.info("SkillLoader initialized")
    
    # ========================================================================
    # Git Repository Management
    # ========================================================================
    
    def add_git_repository(
        self,
        git_url: str,
        source_name: Optional[str] = None,
        branch: str = "main",
        auto_update: bool = False,
        db: Optional[Session] = None
    ) -> Dict[str, Any]:
        """
        Clone a Git repository and index all skills.
        
        Args:
            git_url: Git repository URL
            source_name: Friendly name (auto-generated if None)
            branch: Git branch to clone (default: main)
            auto_update: Enable auto-updates (default: False)
            db: Database session (uses self.db if None)
            
        Returns:
            {
                "source_id": int,
                "source_name": str,
                "skills_discovered": int,
                "skills": [{"name": str, "id": int}, ...],
                "status": "success" | "error",
                "error": str | None
            }
        """
        start_time = datetime.now()
        db = db or self.db
        
        if not db:
            raise ValueError("Database session required")
        
        try:
            # 1-3. Validate the URL/source name and check for a name clash
            source_name, validation_error = self._validate_new_git_source(db, git_url, source_name)
            if validation_error:
                return validation_error

            # 4-6. Clone, create the SkillSource record, and index its skills
            clone_outcome = self._clone_and_create_git_source(db, git_url, source_name, branch, auto_update)
            if clone_outcome["status"] == "error":
                return clone_outcome

            skill_source = clone_outcome["skill_source"]
            index_result = clone_outcome["index_result"]
            commit_sha = clone_outcome["commit_sha"]

            # 7. Log audit
            self._log_git_repository_added(db, skill_source, git_url, commit_sha, index_result, start_time)

            logger.info(f"Successfully added Git repository: {source_name} ({len(index_result['skills'])} skills)")

            return {
                "status": "success",
                "source_id": skill_source.id,
                "source_name": source_name,
                "skills_discovered": len(index_result["skills"]),
                "skills": index_result["skills"],
                "commit_sha": commit_sha
            }

        except Exception as e:
            logger.error(f"Error adding Git repository: {e}", exc_info=True)

            if db:
                db.rollback()

            return {
                "status": "error",
                "error": str(e)
            }

    def _validate_new_git_source(
        self, db: Session, git_url: str, source_name: Optional[str]
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Validate the URL and source name, and check for a name clash.

        Returns (resolved_source_name, None) on success, or
        (None, error_response_dict) on failure.
        """
        is_valid, error_msg = validate_git_url(git_url)
        if not is_valid:
            logger.error(f"Invalid Git URL: {error_msg}")
            return None, {"status": "error", "error": error_msg}

        source_name, name_error = _resolve_and_validate_source_name(git_url, source_name)
        if name_error:
            logger.error(f"Invalid source name: {name_error}")
            return None, {"status": "error", "error": name_error}

        existing_source = db.query(SkillSource).filter(
            SkillSource.source_name == source_name
        ).first()
        if existing_source:
            return None, {
                "status": "error",
                "error": f"Source '{source_name}' already exists. Use update_git_repository() instead."
            }

        return source_name, None

    def _clone_and_create_git_source(
        self,
        db: Session,
        git_url: str,
        source_name: str,
        branch: str,
        auto_update: bool,
    ) -> Dict[str, Any]:
        """Clone the repo, create its SkillSource row, and index its skills.

        Returns {"status": "error", "error": ...} on clone failure, or
        {"status": "success", "skill_source": ..., "index_result": ..., "commit_sha": ...}.
        """
        local_path = os.path.join(SkillLoaderConfig.SKILLS_BASE_DIR, source_name)
        logger.info(f"Cloning {git_url} to {local_path}...")

        clone_result = self._git_clone(git_url, local_path, branch)
        if not clone_result["success"]:
            return {
                "status": "error",
                "error": f"Git clone failed: {clone_result['error']}"
            }

        commit_sha = clone_result["commit_sha"]
        skill_source = SkillSource(
            source_name=source_name,
            source_type="git",
            git_url=git_url,
            git_branch=branch,
            git_commit_sha=commit_sha,
            local_cache_path=local_path,
            auto_update=auto_update,
            status="syncing"
        )
        db.add(skill_source)
        db.flush()  # Get ID

        index_result = self._index_repository(db, skill_source.id, local_path)
        self.clear_caches()  # new/updated skills are served immediately

        skill_source.skills_discovered = len(index_result["skills"])
        skill_source.status = "active"
        skill_source.last_sync_at = datetime.now()
        skill_source.last_sync_status = "success"
        db.commit()

        return {
            "status": "success",
            "skill_source": skill_source,
            "index_result": index_result,
            "commit_sha": commit_sha,
        }

    def _log_git_repository_added(
        self,
        db: Session,
        skill_source: SkillSource,
        git_url: str,
        commit_sha: str,
        index_result: Dict[str, Any],
        start_time: datetime,
    ) -> None:
        """Write the sync audit entry for a newly added Git repository source."""
        execution_time_ms = int((datetime.now() - start_time).total_seconds() * 1000)
        self._log_audit(
            db=db,
            source_id=skill_source.id,
            action="sync",
            status="success",
            action_details={
                "git_url": git_url,
                "commit_sha": commit_sha,
                "skills_discovered": len(index_result["skills"])
            },
            execution_time_ms=execution_time_ms
        )

    def update_git_repository(
        self,
        source_name: str,
        db: Optional[Session] = None
    ) -> Dict[str, Any]:
        """
        Update a Git repository (git pull) and re-index skills.
        
        Args:
            source_name: Name of the skill source
            db: Database session
            
        Returns:
            {
                "status": "success" | "error",
                "changes": {"added": [], "updated": [], "removed": []},
                "old_commit": str,
                "new_commit": str
            }
        """
        db = db or self.db
        
        if not db:
            raise ValueError("Database session required")
        
        try:
            # 1. Get source
            source = db.query(SkillSource).filter(
                SkillSource.source_name == source_name
            ).first()
            
            if not source:
                return {"status": "error", "error": f"Source '{source_name}' not found"}
            
            if source.source_type != "git":
                return {"status": "error", "error": "Source is not a Git repository"}
            
            old_commit = source.git_commit_sha
            
            # 2. Git pull
            logger.info(f"Updating Git repository: {source_name}")
            
            pull_result = self._git_pull(source.local_cache_path)
            
            if not pull_result["success"]:
                return {"status": "error", "error": f"Git pull failed: {pull_result['error']}"}
            
            new_commit = pull_result["commit_sha"]
            
            # 3. Check if there are changes
            if old_commit == new_commit:
                logger.info(f"No changes in repository {source_name}")
                return {
                    "status": "success",
                    "changes": {"added": [], "updated": [], "removed": []},
                    "old_commit": old_commit,
                    "new_commit": new_commit,
                    "message": "No changes"
                }
            
            # 4. Re-index repository
            source.status = "syncing"
            db.commit()
            
            index_result = self._index_repository(db, source.id, source.local_cache_path)
            
            # 5. Update source
            source.git_commit_sha = new_commit
            source.skills_discovered = len(index_result["skills"])
            source.status = "active"
            source.last_sync_at = datetime.now()
            source.last_sync_status = "success"
            
            db.commit()
            
            # 6. Clear caches
            self.clear_caches()
            
            logger.info(f"Successfully updated repository: {source_name}")
            
            return {
                "status": "success",
                "changes": index_result.get("changes", {}),
                "old_commit": old_commit,
                "new_commit": new_commit
            }
            
        except Exception as e:
            logger.error(f"Error updating Git repository: {e}", exc_info=True)
            
            if db:
                db.rollback()
            
            return {"status": "error", "error": str(e)}
    
    def rollback_git_repository(
        self,
        source_name: str,
        commit_sha: str,
        db: Optional[Session] = None
    ) -> Dict[str, Any]:
        """
        Rollback a Git repository to a specific commit.
        
        Args:
            source_name: Name of the skill source
            commit_sha: Commit SHA to rollback to
            db: Database session
            
        Returns:
            {"status": "success" | "error", "error": str | None}
        """
        db = db or self.db
        
        if not db:
            raise ValueError("Database session required")
        
        try:
            # 1. Get source
            source = db.query(SkillSource).filter(
                SkillSource.source_name == source_name
            ).first()
            
            if not source:
                return {"status": "error", "error": f"Source '{source_name}' not found"}

            # CodeQL py/command-line-injection: commit_sha is caller-supplied and
            # goes straight into `git checkout <commit_sha>` below.
            is_valid, error_msg = _secure_validate_commit_sha(commit_sha)
            if not is_valid:
                return {"status": "error", "error": f"Invalid commit SHA: {error_msg}"}

            # 2. Git checkout
            logger.info(f"Rolling back {source_name} to {commit_sha}")

            checkout_result = self._git_checkout(source.local_cache_path, commit_sha)
            
            if not checkout_result["success"]:
                return {"status": "error", "error": f"Git checkout failed: {checkout_result['error']}"}
            
            # 3. Re-index
            source.status = "syncing"
            db.commit()
            
            index_result = self._index_repository(db, source.id, source.local_cache_path)
            
            # 4. Update source
            source.git_commit_sha = commit_sha
            source.skills_discovered = len(index_result["skills"])
            source.status = "active"
            source.last_sync_at = datetime.now()
            
            db.commit()
            
            # 5. Clear caches
            self.clear_caches()
            
            logger.info(f"Successfully rolled back {source_name} to {commit_sha}")
            
            return {"status": "success"}
            
        except Exception as e:
            logger.error(f"Error rolling back Git repository: {e}", exc_info=True)
            
            if db:
                db.rollback()
            
            return {"status": "error", "error": str(e)}
    
    # ========================================================================
    # Git Operations (Private)
    # ========================================================================
    
    def _git_clone(self, git_url: str, local_path: str, branch: str) -> Dict[str, Any]:
        """Execute git clone with sanitized inputs (PRD-70 FIX-01)."""
        try:
            # Validate branch to prevent argument injection
            ok, err = _secure_validate_branch(branch)
            if not ok:
                return {"success": False, "error": f"Invalid branch: {err}"}

            # Remove directory if exists
            if os.path.exists(local_path):
                shutil.rmtree(local_path)

            # Build safe command with -- separator
            cmd = build_git_clone_cmd(git_url, local_path, branch=branch, depth=50)

            result = subprocess.run(
                cmd,
                timeout=SkillLoaderConfig.GIT_CLONE_TIMEOUT,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                return {
                    "success": False,
                    "error": result.stderr
                }
            
            # Get commit SHA
            commit_sha = self._get_commit_sha(local_path)
            
            return {
                "success": True,
                "commit_sha": commit_sha
            }
            
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Git clone timeout after {SkillLoaderConfig.GIT_CLONE_TIMEOUT} seconds"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def _git_pull(self, local_path: str) -> Dict[str, Any]:
        """Execute git pull"""
        try:
            cmd = ["git", "-C", local_path, "pull"]
            
            result = subprocess.run(
                cmd,
                timeout=SkillLoaderConfig.GIT_PULL_TIMEOUT,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                return {
                    "success": False,
                    "error": result.stderr
                }
            
            # Get new commit SHA
            commit_sha = self._get_commit_sha(local_path)
            
            return {
                "success": True,
                "commit_sha": commit_sha
            }
            
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Git pull timeout after {SkillLoaderConfig.GIT_PULL_TIMEOUT} seconds"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def _git_checkout(self, local_path: str, commit_sha: str) -> Dict[str, Any]:
        """Execute git checkout"""
        try:
            cmd = ["git", "-C", local_path, "checkout", commit_sha]
            
            result = subprocess.run(
                cmd,
                timeout=60,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                return {
                    "success": False,
                    "error": result.stderr
                }
            
            return {"success": True}
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def _get_commit_sha(self, local_path: str) -> str:
        """Get current commit SHA"""
        try:
            cmd = ["git", "-C", local_path, "rev-parse", "HEAD"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            return result.stdout.strip()
        except Exception as e:
            logger.warning(f"Failed to get commit SHA: {e}")
            return "unknown"
    
    # ========================================================================
    # Repository Indexing
    # ========================================================================
    
    def _index_repository(
        self,
        db: Session,
        source_id: int,
        repo_path: str
    ) -> Dict[str, Any]:
        """
        Index all skills in a repository.
        
        Discovers SKILL.md files and creates/updates Skill records.
        
        Returns:
            {
                "skills": [{"id": int, "name": str}, ...],
                "changes": {"added": [], "updated": [], "removed": []}
            }
        """
        skills = []
        changes = {"added": [], "updated": [], "removed": []}
        
        # Find all SKILL.md files
        repo_path_obj = Path(repo_path)
        skill_files = list(repo_path_obj.rglob("SKILL.md"))
        
        logger.info(f"Found {len(skill_files)} SKILL.md files in {repo_path}")
        
        for skill_file in skill_files:
            try:
                # Read SKILL.md
                content = skill_file.read_text(encoding='utf-8')
                
                # Parse YAML frontmatter
                yaml_data, markdown_body = parse_yaml_frontmatter(content)
                
                if not yaml_data:
                    logger.warning(f"Skipping {skill_file} - no valid YAML frontmatter")
                    continue
                
                # Validate required fields
                if 'name' not in yaml_data or 'description' not in yaml_data:
                    logger.warning(f"Skipping {skill_file} - missing required fields (name, description)")
                    continue
                
                skill_name = yaml_data['name']
                skill_dir = skill_file.parent
                
                # Security check
                is_safe, dangerous_matches = scan_for_dangerous_patterns(content)
                if not is_safe:
                    logger.warning(f"Skipping {skill_name} - contains dangerous patterns: {dangerous_matches}")
                    continue
                
                # Check if skill exists. Git-imported skills are marketplace-only
                # (workspace_id IS NULL); without this scope a re-import would match
                # workspace forks of the same name and corrupt them.
                existing_skill = db.query(Skill).filter(
                    Skill.name == skill_name,
                    Skill.skill_source == str(source_id),
                    Skill.workspace_id.is_(None),
                ).first()
                
                if existing_skill:
                    # Update existing skill
                    existing_skill.description = yaml_data.get('description', '')
                    existing_skill.skill_version = yaml_data.get('version', '1.0.0')
                    existing_skill.prompt_template = markdown_body
                    existing_skill.filesystem_path = str(skill_dir)
                    existing_skill.tags = yaml_data.get('tags', [])
                    existing_skill.skill_metadata = yaml_data
                    existing_skill.last_sync_at = datetime.now()
                    
                    skill = existing_skill
                    changes["updated"].append(skill_name)
                else:
                    # Create new skill
                    skill = Skill(
                        name=skill_name,
                        description=yaml_data.get('description', ''),
                        skill_type=yaml_data.get('skill_type', 'custom'),
                        category=yaml_data.get('category', 'general'),
                        skill_version=yaml_data.get('version', '1.0.0'),
                        skill_source=str(source_id),
                        prompt_template=markdown_body,
                        filesystem_path=str(skill_dir),
                        tags=yaml_data.get('tags', []),
                        skill_metadata=yaml_data,
                        is_active=True,
                        last_sync_at=datetime.now()
                    )
                    
                    db.add(skill)
                    db.flush()  # Get ID
                    
                    changes["added"].append(skill_name)
                
                # Index files for progressive disclosure
                self._index_skill_files(db, skill.id, skill_dir)
                
                skills.append({"id": skill.id, "name": skill_name})
                
            except Exception as e:
                logger.error(f"Error indexing {skill_file}: {e}", exc_info=True)
                continue
        
        db.commit()
        
        logger.info(f"Indexed {len(skills)} skills: {changes}")
        
        return {
            "skills": skills,
            "changes": changes
        }
    
    def _index_skill_files(
        self,
        db: Session,
        skill_id: int,
        skill_dir: Path
    ):
        """
        Index all files in a skill directory for progressive disclosure.
        """
        # Delete existing file records
        db.query(SkillFile).filter(SkillFile.skill_id == skill_id).delete()
        
        skill_dir_path = Path(skill_dir)
        
        # Index all files
        for file_path in skill_dir_path.rglob("*"):
            if not file_path.is_file():
                continue
            
            relative_path = file_path.relative_to(skill_dir_path)
            
            # Determine file type and load level
            if file_path.name == "SKILL.md":
                file_type = "core"
                load_level = 2
            elif file_path.suffix == ".md":
                file_type = "resource"
                load_level = 3
            elif file_path.parent.name == "scripts":
                file_type = "script"
                load_level = 3
            elif file_path.parent.name in ["examples", "data"]:
                file_type = "example"
                load_level = 3
            else:
                # Skip unknown files
                continue
            
            # Read file for token estimation
            try:
                content = file_path.read_text(encoding='utf-8')
                estimated_tokens = estimate_tokens(content)
                file_size = len(content.encode('utf-8'))
            except Exception as e:
                logger.warning(f"Could not read {file_path}: {e}")
                estimated_tokens = 0
                file_size = 0
            
            # Create SkillFile record
            skill_file = SkillFile(
                skill_id=skill_id,
                file_path=str(relative_path),
                file_type=file_type,
                load_level=load_level,
                file_size_bytes=file_size,
                estimated_tokens=estimated_tokens
            )
            
            db.add(skill_file)
        
        db.commit()
    
    # ========================================================================
    # Progressive Disclosure - Level 1: Metadata
    # ========================================================================
    
    def load_metadata_for_skill(self, skill: Skill) -> Optional[Dict[str, Any]]:
        """Load Level 1 metadata for an already-resolved Skill row, cached by skill.id."""
        if not skill:
            return None

        if skill.id is not None and skill.id in self.metadata_cache:
            logger.debug(f"Metadata cache hit: skill_id={skill.id}")
            return dict(self.metadata_cache[skill.id])

        if skill.skill_metadata:
            metadata = dict(skill.skill_metadata)
        else:
            metadata = {
                "name": skill.name,
                "description": skill.description,
                "version": skill.skill_version or "1.0.0",
                "skill_type": skill.skill_type,
                "category": skill.category,
                "tags": list(skill.tags) if skill.tags else [],
            }

        metadata["id"] = skill.id

        if skill.id is not None:
            self.metadata_cache[skill.id] = metadata

        logger.debug(f"Loaded metadata for skill_id={skill.id} ({skill.name})")
        return dict(metadata)

    def load_skill_metadata(
        self,
        skill_name: str,
        db: Optional[Session] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Load Level 1: Skill metadata only (YAML frontmatter).
        
        This is always loaded - very lightweight (~50 tokens per skill).
        
        Args:
            skill_name: Name of the skill
            db: Database session
            
        Returns:
            Metadata dict or None if skill not found
        """
        db = db or self.db
        
        if not db:
            raise ValueError("Database session required")
        
        try:
            skill = db.query(Skill).filter(
                Skill.name == skill_name,
                Skill.is_active == True
            ).first()
            
            if not skill:
                logger.warning(f"Skill not found: {skill_name}")
                return None

            return self.load_metadata_for_skill(skill)
            
        except Exception as e:
            logger.error(f"Error loading skill metadata: {e}", exc_info=True)
            return None
    
    # ========================================================================
    # Builtin-core runtime freshness
    # ========================================================================

    # Builtin skill name → its generated seed file, built from the built-in
    # skills manifest (core/seeds/skills/manifest.json), which the boot seeder
    # and scripts/sync-skills.py read too. platform-management stays at
    # core/seeds/platform-management-skill.md.
    _BUILTIN_PATHS: Dict[str, Path] = builtin_skill_paths()

    def _refresh_builtin_if_stale(self, skill, db: Session) -> Optional[str]:
        """Check if a builtin skill's DB row is stale vs its seed file.

        Compares SHA-256 of the seed's body against skill.content_hash.
        If different, updates prompt_template + content_hash inline (~5ms).
        Returns the (possibly refreshed) prompt_template, or None to fall through.
        """
        disk_path = self._BUILTIN_PATHS.get(skill.name)
        seed = read_seed(disk_path) if disk_path else None
        if seed is None or skill.content_hash == seed.content_hash:
            return skill.prompt_template

        # Stale — update DB inline
        skill.prompt_template = seed.body
        skill.content_hash = seed.content_hash
        try:
            db.commit()
            logger.info("Refreshed builtin skill '%s' from disk (hash=%s…)", skill.name, seed.content_hash[:12])
        except Exception:
            db.rollback()
            logger.warning("Failed to refresh builtin skill '%s' — using DB version", skill.name, exc_info=True)

        return skill.prompt_template

    # ========================================================================
    # Progressive Disclosure - Level 2: Core Content
    # ========================================================================
    
    def load_skill_core(
        self,
        skill_name: str,
        db: Optional[Session] = None
    ) -> Optional[str]:
        """
        Load Level 2: Core skill content (SKILL.md markdown body).
        
        This is loaded when the skill is relevant to a task (~2000 tokens).
        
        Args:
            skill_name: Name of the skill
            db: Database session
            
        Returns:
            Core content string or None if skill not found
        """
        db = db or self.db
        
        if not db:
            raise ValueError("Database session required")
        
        try:
            skill = db.query(Skill).filter(
                Skill.name == skill_name,
                Skill.is_active == True
            ).first()
            
            if not skill:
                logger.warning(f"Skill not found: {skill_name}")
                return None

            return self.load_core_for_skill(skill, db)
        except Exception as e:
            logger.error(f"Error loading skill core content: {e}", exc_info=True)
            return None

    def _resolve_core_content(self, skill: Skill, db: Session) -> Optional[str]:
        """Resolve Level 2 core body from builtin seed, DB prompt_template, SKILL.md, or legacy fields."""
        # Builtin freshness check. PRD-202 S1: the canonical scheme matches the legacy
        # tags (``builtin-core``/``builtin-seeds``) and ``builtin:<name>`` alike.
        from modules.agents.services.skill_source_scheme import scheme_of
        if scheme_of(skill.skill_source) == "builtin":
            refreshed = self._refresh_builtin_if_stale(skill, db)
            if refreshed:
                return refreshed

        if skill.prompt_template:
            return skill.prompt_template

        if skill.filesystem_path:
            skill_md_path = Path(skill.filesystem_path) / "SKILL.md"
            if skill_md_path.exists():
                content = skill_md_path.read_text(encoding='utf-8')
                _, markdown_body = parse_yaml_frontmatter(content)
                if markdown_body:
                    return markdown_body

        return skill.implementation or skill.description

    def load_core_for_skill(self, skill: Skill, db: Session) -> Optional[str]:
        """Level 2 body of a row the caller already resolved: no name lookup, cached by skill.id.

        A lookup by name can return another row of that name (a workspace fork, a git
        import); callers holding a resolved Skill row read it here (PRD-263 US-062).
        """
        if not skill:
            return None

        if skill.id is not None and skill.id in self.core_content_cache:
            logger.debug(f"Core content cache hit: skill_id={skill.id}")
            return self.core_content_cache[skill.id]

        core_content = self._resolve_core_content(skill, db)

        if core_content:
            if skill.id is not None:
                self.core_content_cache[skill.id] = core_content
            tokens = estimate_tokens(core_content)
            logger.info(f"Loaded core content for skill_id={skill.id} ({skill.name}): ~{tokens} tokens")
        else:
            logger.warning(f"No core content found for skill_id={skill.id} ({skill.name})")

        return core_content

    # ========================================================================
    # Progressive Disclosure - Level 3: Resources
    # ========================================================================

    def _record_resource_load(
        self,
        skill: Skill,
        resource_path: str,
        content: str,
        db: Optional[Session],
    ) -> None:
        """Log and audit a Level 3 resource load."""
        tokens = estimate_tokens(content)
        logger.info(f"Loaded resource {resource_path} for skill_id={skill.id} ({skill.name}): ~{tokens} tokens")
        audit_db = db or self.db
        if audit_db is not None:
            self._log_audit(
                db=audit_db,
                skill_id=skill.id,
                action="load_resource",
                status="success",
                action_details={"resource_path": resource_path, "tokens": tokens}
            )

    def load_resource_for_skill(
        self,
        skill: Skill,
        resource_path: str,
        db: Optional[Session] = None
    ) -> Optional[str]:
        """Load Level 3 resource file for an already-resolved Skill row, cached by skill.id."""
        if not skill or not skill.filesystem_path:
            logger.warning(f"Skill not found or no filesystem path: skill_id={getattr(skill, 'id', None)}")
            return None

        # CodeQL py/path-injection: resource_path is caller-supplied; validate with
        # _secure_validate_skill_path and confine via os.path.realpath + prefix guard
        # so filesystem operations only ever touch the normalized, bounded path.
        is_valid, error_msg = _secure_validate_skill_path(resource_path, skill.filesystem_path)
        if not is_valid:
            logger.warning(f"Rejected resource path for skill_id={skill.id} ({skill.name}): {error_msg}")
            return None

        base_dir = os.path.realpath(skill.filesystem_path)
        full_path = os.path.realpath(os.path.join(base_dir, resource_path))
        if not full_path.startswith(base_dir + os.sep):
            logger.warning(f"Rejected resource path for skill_id={skill.id} ({skill.name}): escapes base directory")
            return None

        cache_key = f"{skill.id}:{resource_path}"
        if skill.id is not None:
            cached = self.resource_cache.get(cache_key)
            if cached is not None:
                logger.debug(f"Resource cache hit: {cache_key}")
                return cached

        if not os.path.isfile(full_path):
            logger.warning(f"Resource not found: {full_path}")
            return None

        try:
            with open(full_path, encoding='utf-8') as f:
                content = f.read()
        except (OSError, UnicodeDecodeError) as e:
            logger.error(f"Error reading skill resource {full_path}: {e}", exc_info=True)
            return None

        if skill.id is not None:
            self.resource_cache.put(cache_key, content)

        self._record_resource_load(skill, resource_path, content, db)
        return content

    def load_skill_resource(
        self,
        skill_name: str,
        resource_path: str,
        db: Optional[Session] = None
    ) -> Optional[str]:
        """
        Load Level 3: Specific resource file on-demand.
        
        This is only loaded when explicitly requested (variable tokens).
        
        Args:
            skill_name: Name of the skill
            resource_path: Relative path to resource file
            db: Database session
            
        Returns:
            Resource content string or None if not found
        """
        db = db or self.db
        
        if not db:
            raise ValueError("Database session required")
        
        try:
            skill = db.query(Skill).filter(
                Skill.name == skill_name,
                Skill.is_active == True
            ).first()
            
            if not skill:
                logger.warning(f"Skill not found: {skill_name}")
                return None

            return self.load_resource_for_skill(skill, resource_path, db=db)
            
        except Exception as e:
            logger.error(f"Error loading skill resource: {e}", exc_info=True)
            return None
    
    # ========================================================================
    # Script Execution Support
    # ========================================================================
    
    def get_skill_script_path(
        self,
        skill_name: str,
        script_name: str,
        db: Optional[Session] = None
    ) -> Optional[str]:
        """
        Get absolute path to a skill script for execution.
        
        Args:
            skill_name: Name of the skill
            script_name: Name of the script file
            db: Database session
            
        Returns:
            Absolute path to script or None if not found
        """
        db = db or self.db
        
        if not db:
            raise ValueError("Database session required")
        
        try:
            # Get skill
            skill = db.query(Skill).filter(
                Skill.name == skill_name,
                Skill.is_active == True
            ).first()
            
            if not skill or not skill.filesystem_path:
                return None
            
            skill_dir = Path(skill.filesystem_path)
            
            # Try direct path
            script_path = skill_dir / script_name
            if script_path.exists():
                return str(script_path)
            
            # Try scripts/ subdirectory
            script_path = skill_dir / "scripts" / script_name
            if script_path.exists():
                return str(script_path)
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting script path: {e}", exc_info=True)
            return None
    
    # ========================================================================
    # Utilities
    # ========================================================================
    
    def invalidate_skill(self, skill_id: int) -> None:
        """Evict all cached progressive disclosure entries for a single skill ID."""
        self.metadata_cache.pop(skill_id, None)
        self.core_content_cache.pop(skill_id, None)
        self.resource_cache.delete_prefix(f"{skill_id}:")

    def clear_caches(self):
        """Clear all caches"""
        self.metadata_cache.clear()
        self.core_content_cache.clear()
        self.resource_cache.clear()
        logger.info("Cleared all skill caches")
    
    def _log_audit(
        self,
        db: Session,
        action: str,
        status: str,
        skill_id: Optional[int] = None,
        source_id: Optional[int] = None,
        action_details: Optional[Dict] = None,
        execution_time_ms: Optional[int] = None
    ):
        """Log audit entry"""
        try:
            audit_log = SkillAuditLog(
                skill_id=skill_id,
                source_id=source_id,
                action=action,
                action_details=action_details,
                status=status,
                execution_time_ms=execution_time_ms
            )
            db.add(audit_log)
            db.commit()
        except Exception as e:
            logger.error(f"Error logging audit: {e}", exc_info=True)


# ============================================================================
# Singleton Pattern
# ============================================================================

_skill_loader_instance: Optional[SkillLoader] = None


def get_skill_loader(db_session: Optional[Session] = None) -> SkillLoader:
    """
    Get singleton SkillLoader instance.
    
    Args:
        db_session: Database session (required on first call)
        
    Returns:
        SkillLoader instance
    """
    global _skill_loader_instance
    
    if _skill_loader_instance is None:
        _skill_loader_instance = SkillLoader(db_session)
    
    return _skill_loader_instance
