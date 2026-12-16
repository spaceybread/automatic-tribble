"""Reads the XML that McIDAS-V and IDV use for bundles. It only describes objects here: nothing in a file is ever run."""
import base64, struct, xml.etree.ElementTree as ET
import numpy as np


class Obj(dict):
    """A described Java object: its properties, with the short class name in .cls and constructor values under '_args'."""
    cls = ""


_NUM = {"int": int, "long": int, "short": int, "byte": int, "integer": int, "float": float, "double": float}


def parse(data, limit=400_000_000):
    if len(data) > limit: raise ValueError("This bundle is too large to read")
    if b"<!DOCTYPE" in data[:4000] or b"<!ENTITY" in data[:4000]: raise ValueError("This file is not a plain bundle")          # entity tricks have no place here
    try: root = ET.fromstring(data)
    except ET.ParseError:
        try: root = ET.fromstring(data.decode("latin-1").encode("utf-8").replace(b'encoding="ISO-8859-1"', b'encoding="UTF-8"', 1))
        except ET.ParseError as e: raise ValueError(f"This is not a bundle, or it is damaged ({e})") from None
    return _read(root, {})


def _read(e, ids):
    t = e.tag
    if t == "null": return None
    if t == "string": return e.get("stringvalue") if e.get("stringvalue") is not None else (e.text or "").strip()
    k = t.split(".")[-1].lower()
    if k == "boolean": return (e.text or "").strip() == "true"
    if k in _NUM:
        s = (e.text or "0").strip()
        try: return _NUM[k](s)
        except ValueError:
            try: return float(s)
            except ValueError: return None
    if t == "parray": return array((e.text or "").strip())
    if t == "array": return [_read(c, ids) for c in e]
    if t != "object": return (e.text or "").strip() or t
    if e.get("idref"): return ids.get(e.get("idref"))
    c = (e.get("class") or "").split(".")[-1]
    if c in ("Hashtable", "HashMap", "LinkedHashMap", "TreeMap", "Properties"):
        d = {}; e.get("id") and ids.__setitem__(e.get("id"), d)
        for m in e.findall("method"):
            a = [_read(x, ids) for x in m]
            if m.get("name") == "put" and len(a) == 2: d[a[0] if isinstance(a[0], (str, int, float)) else str(a[0])] = a[1]
        return d
    if c in ("ArrayList", "Vector", "LinkedList", "HashSet"):
        l = []; e.get("id") and ids.__setitem__(e.get("id"), l)
        for m in e.findall("method"): l.extend(_read(x, ids) for x in m)
        return l
    o = Obj(); o.cls = c; e.get("id") and ids.__setitem__(e.get("id"), o); n = e.find("constructor")
    if n is not None: o["_args"] = [_read(x, ids) for x in n]
    for x in e.findall("object"):                                # a RealType keeps its name in a bare list
        q = _read(x, ids)
        if isinstance(q, list) and q and isinstance(q[0], str): o["_name"] = q[0]
    for p in e.findall("property"): k = list(p); o[p.get("name")] = _read(k[0], ids) if k else None
    return o


def array(text):
    """Numbers from a serialized Java array of float, int or double. Anything else gives None."""
    try: b = base64.b64decode(text)
    except ValueError: return None
    if b[:4] != b"\xac\xed\x00\x05" or b[4:8] != b"ur\x00\x02" or b[8:9] != b"[": return None
    kind = {b"F": ">f4", b"I": ">i4", b"D": ">f8"}.get(b[9:10])
    if kind is None: return None
    i = b.find(b"xp", 10)
    if i < 0 or i > 40: return None
    n, = struct.unpack(">i", b[i + 2:i + 6]); a = np.frombuffer(b[i + 6:], kind, count=min(n, (len(b) - i - 6) // np.dtype(kind).itemsize)); return a.astype(kind[1:])
