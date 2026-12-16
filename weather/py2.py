"""Turns Python 2 scripts, as McIDAS-V's Jython ran them, into Python 3."""
import ast, re, warnings


def to_python3(source, name="script"):
    """The same script in Python 3, comments and layout kept. Raises SyntaxError when it was not valid to begin with."""
    s = source.replace("\r\n", "\n").replace("\r", "\n").expandtabs(8).lstrip("\ufeff"); s = s if s.endswith("\n") else s + "\n"
    old = re.search(r"^\s*(print\s+[^(=\s]|print\s*$|exec\s+[^(]|except\s+[\w.()\s,]+,\s*\w+\s*:|raise\s+\w+\s*,)", s, re.M) or re.search(r"\bprint\s*>>|<>|\b0[0-7]+\b(?![.\d])|`|\b(xrange|unicode|basestring|raw_input|iteritems|itervalues|iterkeys|has_key|long)\b|\bur?'|\d[lL]\b", s)
    try: ast.parse(s); fine = not old
    except SyntaxError: fine = False
    if not fine:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); from lib2to3 import refactor
            from lib2to3.pgen2 import parse, tokenize
        fix = [f"lib2to3.fixes.fix_{x}" for x in "apply basestring dict except exec execfile filter funcattrs has_key idioms imports input intern long map ne next nonzero numliterals paren print raise raw_input reduce repr standarderror tuple_params types unicode urllib xrange zip".split() if x != "idioms"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); flags = {"print_function": True} if re.search(r"from\s+__future__\s+import.*print_function", s) else {}
            try: s = str(refactor.RefactoringTool(fix, flags, None).refactor_string(s, name))
            except (parse.ParseError, tokenize.TokenError) as e: raise SyntaxError(f"{name} is not a valid script: {e}") from None
    try: ast.parse(s)
    except SyntaxError as e: raise SyntaxError(f"{name}, line {e.lineno}: {e.msg}") from None
    if not re.search(r"from\s+__future__\s+import.*\bdivision\b", source): s = _divide(s)
    # one flat list, as McIDAS-V gave it
    return re.sub(r"\.values\.tolist\(\)", ".values.reshape(1, -1).tolist()", s)


def _divide(s):
    """In Python 2, 7 / 2 is 3. Where both sides might be whole numbers, / becomes div(), which does the same."""
    t = ast.parse(s); lines = [x.encode() for x in s.split("\n")]; at = [0]
    for l in lines: at.append(at[-1] + len(l) + 1)
    b = s.encode(); pos = lambda l, c: at[l - 1] + c; edits = []
    real = lambda n: isinstance(n, ast.Constant) and isinstance(n.value, float) or isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "float" or isinstance(n, ast.UnaryOp) and real(n.operand) or isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)) and (real(n.left) or real(n.right))
    def slash(a, z):
        """Where the / is between two offsets, skipping brackets and comments."""
        i = a
        while i < z:
            if b[i:i + 1] == b"#": i = b.find(b"\n", i); continue
            if b[i:i + 1] == b"/": return i
            i += 1
        return None
    for n in ast.walk(t):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and not real(n.left) and not real(n.right):
            a, z = pos(n.lineno, n.col_offset), pos(n.end_lineno, n.end_col_offset); k = slash(pos(n.left.end_lineno, n.left.end_col_offset), z)
            if k is None: continue
            w = 1 if b[k - 1:k] == b" " else 0; edits += [(a, 0, b"div(", a - z), (k - w, 1 + w + (1 if b[k + 1:k + 2] == b" " else 0), b", ", 0), (z, 0, b")", 1)]
        elif isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Div) and isinstance(n.target, (ast.Name, ast.Attribute)) and not real(n.value):
            a, z = pos(n.lineno, n.col_offset), pos(n.end_lineno, n.end_col_offset); v = pos(n.value.lineno, n.value.col_offset); name = ast.unparse(n.target).encode(); edits += [(pos(n.target.end_lineno, n.target.end_col_offset), v - pos(n.target.end_lineno, n.target.end_col_offset), b" = div(" + name + b", ", 0), (z, 0, b")", 1)]
    # at one spot, close before opening; and open the widest first
    for p, cut, new, _ in sorted(edits, key=lambda e: (e[0], e[2] != b")", e[3]), reverse=True): b = b[:p] + new + b[p + cut:]
    return b.decode()
