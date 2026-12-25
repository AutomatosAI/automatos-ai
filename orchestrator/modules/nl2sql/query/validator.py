"""SQL validator — sqlglot AST based (PRD-160 S2).

Replaces the previous regex heuristics with a real parse. Regex could not
reliably see into subqueries/CTEs/UNIONs (the old code blocked them wholesale
as a workaround); the AST validates every SELECT, table and column in the tree.

Security contract (unchanged, now enforced structurally):
  * SELECT-only — any DML/DDL node (INSERT/UPDATE/DELETE/DROP/CREATE/ALTER/
    TRUNCATE/MERGE/GRANT/REVOKE/CALL/COPY/… and ``SELECT … INTO``) is rejected.
  * Single statement only — stacked statements are rejected.
  * Table allowlist — every base table must be in the connection's schema
    metadata (PRD-160 S2: "table allowlist from connection scope").
  * Cross-schema references (``other_schema.table``) are rejected; only the
    default schema (public/dbo/main) is allowed, and a schema the metadata
    itself lists that very table in.
  * LIMIT is injected when missing and capped when above ``max_limit``.
"""
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)

# Schema qualifiers that are NOT treated as a cross-schema escape.
_DEFAULT_SCHEMAS = {"", "public", "dbo", "main"}

# AST node types that must never appear in a read-only query.
_FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
    exp.TruncateTable, exp.Merge, exp.Grant, exp.Command,
)

# Roots that are read-only result expressions.
_READ_ONLY_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)

# PRD-172 F019: side-effecting / dangerous SQL functions that MUST NOT appear
# inside a nominally read-only SELECT. The DML/DDL node walk above cannot see
# these — they are function calls, not statement nodes — so a payload like
# ``SELECT query_to_xml('UPDATE users SET is_admin=true', true, true, '')`` (or
# ``dblink_exec``, ``lo_export``, ``pg_read_file`` …) previously passed the
# SELECT-only check and still mutated data / touched the filesystem / opened a
# network connection. Names are matched case-insensitively against every
# function node in the parsed tree (see ``_forbidden_function_in``). Postgres is
# the primary target (it is what the platform runs) but common cross-engine
# offenders are included for defence-in-depth.
_FORBIDDEN_FUNCTIONS = frozenset({
    # Postgres: run arbitrary SQL (incl. writes) from inside a SELECT.
    "query_to_xml", "query_to_xmlschema", "query_to_xml_and_xmlschema",
    "table_to_xml", "cursor_to_xml",
    # Postgres dblink: execute statements on another (or the same) DB.
    "dblink", "dblink_exec", "dblink_open", "dblink_send_query", "dblink_connect",
    # Server-side filesystem / large objects.
    "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
    "lo_import", "lo_export", "lo_put", "lo_get",
    # Availability / side-effect timing.
    "pg_sleep", "pg_sleep_for", "pg_sleep_until",
    # Config / session mutation and privilege probing.
    "set_config", "pg_reload_conf", "pg_rotate_logfile",
    "pg_terminate_backend", "pg_cancel_backend",
    # Advisory locks hold server-side state.
    "pg_advisory_lock", "pg_advisory_unlock", "pg_advisory_xact_lock",
    # Generic cross-engine offenders.
    "copy", "system", "load_file", "sys_exec", "sys_eval", "xp_cmdshell",
})


# MySQL functions that hold the connection, or a server-side lock that outlives the
# statement. Matched on unrecognised calls only, which is how sqlglot reads them, so a
# column or a literal of the same name (``CAST(sleep AS SIGNED)``) is not refused.
_FORBIDDEN_MYSQL_FUNCTIONS = frozenset({
    "sleep", "benchmark", "get_lock", "release_lock", "release_all_locks",
})


class SQLValidationError(Exception):
    pass


def parser_dialect(source_dialect: Optional[str]) -> Optional[str]:
    """The sqlglot dialect a source's SQL is read and written in: MySQL's own, for its
    backticks and functions, and sqlglot's generic one (None) for every other source."""
    return "mysql" if (source_dialect or "").strip().lower().startswith("mysql") else None


def _folded(identifier: Any, dialect: Optional[str]) -> str:
    """An identifier as the server compares it. MySQL compares a CTE's name as it is written;
    everywhere else an unquoted name folds to lower case, in ASCII only, and a quoted one doesn't."""
    name = getattr(identifier, "name", "") or ""
    if dialect == "mysql" or getattr(identifier, "args", {}).get("quoted"):
        return name
    return "".join(c.lower() if c.isascii() else c for c in name)


def _names_a_cte(table: "exp.Table", dialect: Optional[str]) -> bool:
    """True when ``table`` refers to a CTE it can see: an unqualified name that a WITH around it
    defines, before the definition the table sits in (or in that one, when it is recursive)."""
    if table.args.get("db") or table.args.get("catalog"):
        return False
    name, path, node = _folded(table.this, dialect), [], table.parent
    while node is not None:
        path.append(node)
        node = node.parent
    around = {id(n) for n in path}
    # sqlglot keeps a query's WITH under "with_"; older releases called it "with".
    blocks = [n.args.get("with_") or n.args.get("with") for n in path]
    return any(b is not None and _defines(b, name, around, dialect) for b in blocks)


def _defines(block: "exp.With", name: str, around: Set[int], dialect: Optional[str]) -> bool:
    """Whether ``block`` defines ``name`` for a table whose enclosing nodes are ``around``."""
    for cte in block.expressions:
        alias = cte.args.get("alias")
        same = _folded(alias.this if alias else None, dialect) == name
        if id(cte) in around:  # the table sits in this definition: later ones are out of its sight
            return same and bool(block.args.get("recursive"))
        if same:
            return True
    return False


def _own_schemas(dialect: Optional[str], schema_metadata: Dict[str, Any]) -> Set[str]:
    """The qualifiers a table may carry. MySQL's are databases, where ``public`` or ``main`` is
    someone's own, so a MySQL source may name only the database it was introspected from."""
    if dialect != "mysql":
        return _DEFAULT_SCHEMAS
    return {(t.get("schema") or "").lower() for t in (schema_metadata.get("tables") or [])}


def _listed_in_its_schema(table: "exp.Table", schema_metadata: Dict[str, Any]) -> bool:
    """Whether the source lists ``table`` in the very schema the statement writes before it.
    Names are compared as Postgres compares them. A name that reaches into another database, or
    into a system schema, is never one of the source's own tables."""
    schema, name = _folded(table.args.get("db"), None), _folded(table.this, None)
    if table.args.get("catalog") or schema == "information_schema" or schema.startswith("pg_"):
        return False
    return any(
        (t.get("schema"), t.get("name")) == (schema, name) for t in (schema_metadata.get("tables") or [])
    )


def _refuse_locking_reads(tree: "exp.Expression") -> None:
    """``FOR UPDATE`` and ``FOR SHARE`` hold row locks that make the owner's writers wait."""
    if any(node.args.get("locks") for node in tree.find_all(exp.Query)):
        raise SQLValidationError("Locking reads (FOR UPDATE, FOR SHARE) are not allowed")


def _drop_optimizer_hints(tree: "exp.Expression", reasons: List[str]) -> None:
    """Remove ``/*+ ... */`` hints: MySQL's MAX_EXECUTION_TIME and SET_VAR hints override
    the statement timeout the query runs under."""
    hinted = [node for node in tree.find_all(exp.Select) if node.args.get("hint")]
    for node in hinted:
        node.set("hint", None)
    if hinted:
        reasons.append("optimizer hints removed")


def _function_names(node: "exp.Expression") -> Set[str]:
    """Return the lower-cased name(s) a function-call node is known by.

    PRD-172 F019. sqlglot models a call two ways:
      * ``exp.Anonymous`` — an unknown/user function; its ``.name`` (or the
        ``this`` token) is the identifier as written (e.g. ``query_to_xml``).
      * ``exp.Func`` subclasses — recognised builtins; ``sql_names()`` yields the
        canonical spelling(s) and ``.name`` is often empty. Some Postgres funcs
        (e.g. ``pg_sleep``) parse as ``exp.Anonymous``, others as typed nodes,
        so we check both spellings.
    """
    names: Set[str] = set()
    raw_name = getattr(node, "name", None)
    if raw_name:
        names.add(str(raw_name).lower())
    try:
        if isinstance(node, exp.Func):
            for n in node.sql_names():  # class-level canonical names
                if n:
                    names.add(str(n).lower())
    except Exception:  # noqa: BLE001 — never let name extraction break validation
        pass
    return names


def _forbidden_function_in(tree: "exp.Expression") -> Optional[str]:
    """Return the first denylisted function name found anywhere in *tree*, else None."""
    for node in tree.walk():
        if isinstance(node, (exp.Func, exp.Anonymous)):
            hit = _FORBIDDEN_FUNCTIONS & _function_names(node)
            if isinstance(node, exp.Anonymous):
                hit = hit | (_FORBIDDEN_MYSQL_FUNCTIONS & _function_names(node))
            if hit:
                return sorted(hit)[0]
    return None


class SQLValidator:
    """Validate (and lightly rewrite) a single read-only SQL statement.

    The public surface is unchanged: ``validate_and_rewrite(sql, schema_metadata)``
    returns ``(safe_sql, warnings)`` or raises :class:`SQLValidationError`.
    """

    def __init__(
        self,
        max_limit: int = 1000,
        strict_column_validation: bool = True,
        dialect: Optional[str] = None,
    ):
        self.max_limit = max_limit
        self.strict_column_validation = strict_column_validation
        self.dialect = dialect

    # -- helpers ----------------------------------------------------------------

    def _build_column_map(self, schema_metadata: Dict[str, Any]) -> Dict[Tuple[str, str], Set[str]]:
        """(schema, table) -> set(column_names), lower-cased, from schema metadata. The key
        ("", table) holds the columns of every table of that name, whatever its schema: what a
        statement that writes no schema may mean."""
        column_map: Dict[Tuple[str, str], Set[str]] = {}
        for table in (schema_metadata.get("tables") or []):
            name = (table.get("name") or "").lower()
            cols = {(c.get("name") or "").lower() for c in (table.get("columns") or [])} - {""}
            for key in {((table.get("schema") or "").lower(), name), ("", name)}:
                column_map[key] = column_map.get(key, set()) | cols
        return column_map

    def _listed_names(self, schema_metadata: Dict[str, Any]) -> List[str]:
        """The source's tables as a statement may write them, for the error the writer reads."""
        own_schemas = _own_schemas(self.dialect, schema_metadata)
        return sorted(
            t.get("name") or "" if (t.get("schema") or "").lower() in own_schemas
            else f"{t['schema']}.{t.get('name') or ''}"
            for t in (schema_metadata.get("tables") or [])
        )

    def _check_tables(
        self,
        tree: exp.Expression,
        schema_metadata: Dict[str, Any],
    ) -> None:
        """Enforce the table allowlist + reject cross-schema references."""
        allowed = {
            (t.get("name") or "").lower() for t in (schema_metadata.get("tables") or [])
        }
        own_schemas = _own_schemas(self.dialect, schema_metadata)

        for tbl in tree.find_all(exp.Table):
            name = (tbl.name or "").lower()
            schema_qual = (tbl.db or "").lower()
            if not name or _names_a_cte(tbl, self.dialect):
                continue  # CTE reference, not a base table
            if name not in allowed:
                raise SQLValidationError(
                    f"Reference to unknown table: '{name}'. "
                    f"Available tables: {', '.join(self._listed_names(schema_metadata)[:10])}"
                )
            if schema_qual and schema_qual not in own_schemas and not _listed_in_its_schema(tbl, schema_metadata):
                raise SQLValidationError(
                    f"Cross-schema reference not allowed: '{schema_qual}.{name}'"
                )

    @staticmethod
    def _columns_as_referred_to(
        tree: exp.Expression, column_map: Dict[Tuple[str, str], Set[str]]
    ) -> Dict[Tuple[str, str], Set[str]]:
        """What a column may write before its name, (schema, table) or ("", table or alias),
        -> the columns of the table that means. A CTE's name has none."""
        named: Dict[Tuple[str, str], Set[str]] = {}
        for tbl in tree.find_all(exp.Table):
            schema, base = (tbl.db or "").lower(), (tbl.name or "").lower()
            columns = column_map.get((schema, base)) or column_map.get(("", base)) or set()
            named[(schema, base)] = named[("", base)] = columns
            if tbl.alias:
                named[("", tbl.alias.lower())] = columns
        return named

    def _check_columns(
        self,
        tree: exp.Expression,
        schema_metadata: Dict[str, Any],
    ) -> None:
        """Conservatively reject hallucinated *qualified* columns.

        Only flags ``alias.col`` where the alias resolves to a base table that
        declares columns and ``col`` is not among them. Unqualified columns and
        tables with no declared columns are left alone — we never reject on
        absence of metadata (that was the old regex validator's false-positive).
        """
        column_map = self._build_column_map(schema_metadata)
        if not any(column_map.values()):
            return  # no column metadata anywhere → nothing to validate

        named = self._columns_as_referred_to(tree, column_map)
        invalid: List[str] = []
        for col in tree.find_all(exp.Column):
            tref = (col.table or "").lower()
            cname = (col.name or "").lower()
            if not tref or cname == "*":
                continue
            # Nothing known: a subquery or CTE alias, or a table with no declared columns.
            known = named.get(((col.db or "").lower(), tref)) or named.get(("", tref))
            if known and cname not in known:
                invalid.append(f"{tref}.{cname}")

        if invalid:
            # Every column is under some ("", table) key; five of each table are enough to show.
            sample = [c for (schema, _), cols in column_map.items() if not schema for c in sorted(cols)[:5]]
            raise SQLValidationError(
                f"Reference to unknown column(s): {', '.join(sorted(set(invalid)))}. "
                f"Valid columns include: {', '.join(sample[:10])}"
            )

    def _apply_limit(self, tree: exp.Expression, reasons: List[str]) -> str:
        """Inject LIMIT when missing, cap it when above ``max_limit``."""
        limit = tree.args.get("limit")
        if limit is None:
            tree = tree.limit(self.max_limit)
            reasons.append(f"LIMIT {self.max_limit} injected")
            return tree.sql(dialect=self.dialect)

        current: Optional[int] = None
        try:
            current = int(limit.expression.name)
        except (AttributeError, ValueError, TypeError):
            current = None
        if current is not None and current > self.max_limit:
            reasons.append(f"LIMIT capped from {current} to {self.max_limit}")
            tree = tree.limit(self.max_limit)
        return tree.sql(dialect=self.dialect)

    # -- public -----------------------------------------------------------------

    def validate_and_rewrite(
        self,
        sql: str,
        schema_metadata: Dict[str, Any] | None = None,
    ) -> Tuple[str, List[str]]:
        reasons: List[str] = []
        raw = (sql or "").strip()
        if not raw:
            raise SQLValidationError("Empty query: no SQL provided")
        stripped = raw.rstrip(";").strip()
        if not stripped:
            raise SQLValidationError("Empty query: no SQL provided")

        # Stacked-statement guard (string-literal aware): after the single
        # trailing ';' is removed, any remaining ';' means multiple statements.
        literal_free = re.sub(r"'[^']*'", "''", stripped)
        literal_free = re.sub(r'"[^"]*"', '""', literal_free)
        if ";" in literal_free:
            raise SQLValidationError("Multiple statements not allowed")

        # Parse to an AST. A parse failure on a non-SELECT is reported as the
        # SELECT-only violation it is, not as an opaque parser error.
        try:
            expressions = sqlglot.parse(stripped, read=self.dialect)
        except Exception as e:  # noqa: BLE001
            if not re.match(r"^\s*SELECT\b", stripped, re.IGNORECASE):
                raise SQLValidationError("Only SELECT statements are allowed")
            raise SQLValidationError(f"Could not parse SQL: {e}")

        expressions = [e for e in expressions if e is not None]
        if len(expressions) > 1:
            raise SQLValidationError("Multiple statements not allowed")
        if not expressions:
            raise SQLValidationError("Only SELECT statements are allowed")
        tree = expressions[0]

        # Root must be a read-only result expression …
        if not isinstance(tree, _READ_ONLY_ROOTS):
            raise SQLValidationError("Only SELECT statements are allowed")
        # … 'SELECT … INTO new_table' writes despite the SELECT root …
        if tree.args.get("into") is not None:
            raise SQLValidationError("Only SELECT statements are allowed")
        # … and no write/DDL/command node may hide anywhere in the tree.
        for node in tree.walk():
            if isinstance(node, _FORBIDDEN_NODES):
                raise SQLValidationError("Only SELECT statements are allowed")

        # PRD-172 F019: a SELECT can still mutate via a side-effecting function
        # (e.g. ``SELECT query_to_xml('UPDATE …', …)`` / ``dblink_exec`` /
        # ``lo_export``). The DML-node walk above cannot see those — they are
        # function calls, not statement nodes — so reject any denylisted
        # function found anywhere in the tree.
        forbidden_fn = _forbidden_function_in(tree)
        if forbidden_fn is not None:
            raise SQLValidationError(
                f"Side-effecting function not allowed: {forbidden_fn}"
            )

        if schema_metadata:
            self._check_tables(tree, schema_metadata)
            if self.strict_column_validation:
                self._check_columns(tree, schema_metadata)

        if self.dialect == "mysql":
            _refuse_locking_reads(tree)
            _drop_optimizer_hints(tree, reasons)
        safe_sql = self._apply_limit(tree, reasons)
        return safe_sql, reasons
