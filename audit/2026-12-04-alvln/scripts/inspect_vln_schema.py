import json, sys, os, itertools

def peek(path, n=1):
    print("="*100)
    print("FILE:", path, "bytes=", os.path.getsize(path))
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        try:
            obj = json.load(f)
        except Exception as e:
            print("JSON load failed:", e); return None
    print("TYPE:", type(obj).__name__)
    if isinstance(obj, dict):
        print("TOP KEYS:", list(obj.keys())[:20])
        for k, v in obj.items():
            if isinstance(v, list):
                print(f"  {k}: list len={len(v)}")
                if v:
                    print("   item0 type:", type(v[0]).__name__)
                    print("   item0:", json.dumps(v[0], ensure_ascii=False)[:1500])
                    if isinstance(v[0], dict):
                        print("   item0 keys:", list(v[0].keys()))
                break
    elif isinstance(obj, list):
        print("LIST len:", len(obj))
        if obj:
            print("item0 keys:", list(obj[0].keys()) if isinstance(obj[0], dict) else type(obj[0]))
            print("item0:", json.dumps(obj[0], ensure_ascii=False)[:1500])
    return obj

if __name__ == "__main__":
    for p in sys.argv[1:]:
        peek(p)
