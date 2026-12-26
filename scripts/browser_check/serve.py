"""Check the web app inside any browser, Safari included, with no automation driver.

    python3 scripts/browser_check/serve.py web/public 8797 /tmp/browser_check
    open -a Safari "http://localhost:8797/t/?name=safari"

The page drives the app in a frame and posts what it finds. Results land in the last folder: a log and pictures of the home page.
Add &size=390x664 for one size, or &size=full for the window itself, as on a phone.
"""
import http.server,sys,os,json,base64,re
root,port,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; here=os.path.dirname(os.path.abspath(__file__)); os.makedirs(out,exist_ok=True)
csp=[l.strip().split(': ',1)[1] for l in open(root+'/_headers') if 'Content-Security-Policy' in l][0]
csp=re.sub(r"frame-ancestors[^;]*;?","",csp)
class H(http.server.SimpleHTTPRequestHandler):
    def __init__(s,*a): super().__init__(*a,directory=root)
    def translate_path(s,p): return here+'/'+(os.path.basename(p.split('?')[0]) or 'index.html') if p.startswith('/t/') else super().translate_path(p)
    def end_headers(s): s.send_header('Content-Security-Policy',csp); s.send_header('Cache-Control','no-store'); super().end_headers()
    def do_POST(s):
        d=json.loads(s.rfile.read(int(s.headers['Content-Length']))); n=re.sub(r'\W','',d['name'])
        if 'png' in d: open(f'{out}/{n}.png','wb').write(base64.b64decode(d['png'].split(',')[1]))
        else: open(f'{out}/{n}.json','w').write(json.dumps(d,indent=1))
        s.send_response(204); s.end_headers()
    def log_message(s,*a): pass
http.server.ThreadingHTTPServer(('127.0.0.1',port),H).serve_forever()
