"""Local, offline-capable browser UI. Run: python app.py"""
import argparse, json, threading, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from analysis_core import analyze, simulate, parse_csv, fit_model, FS, CONDITIONS

ROOT=Path(__file__).resolve().parent
STATIC={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8')}
class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data, mime, status=200):
        self.send_response(status); self.send_header('Content-Type',mime); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers();self.wfile.write(data)
    def json(self,data,status=200):
        self.send_bytes(json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8'),'application/json; charset=utf-8',status)
    def do_GET(self):
        path=urlparse(self.path).path
        if path in STATIC:
            file,mime=STATIC[path];self.send_bytes((ROOT/'web'/file).read_bytes(),mime)
        elif path=='/api/health':self.json({'status':'ok','version':'1.0.0'})
        else:self.send_error(404)
    def do_POST(self):
        if self.path!='/api/analyze':self.send_error(404);return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if n<=0 or n>16_000_000:raise ValueError('요청이 비어 있거나 16 MB를 초과합니다.')
            req=json.loads(self.rfile.read(n)); mode=req.get('mode','normal'); meta=req.get('metadata',{})
            if not isinstance(meta,dict):raise ValueError('Invalid metadata')
            meta={str(k)[:40]:str(v)[:200] for k,v in meta.items()}
            if mode=='upload':
                t,a,p,fs=parse_csv(req.get('csv','')); result=analyze(t,a,p,fs,'uploaded',meta)
            else:
                seed=int(req.get('seed',42));
                if not 0<=seed<=2**32-1:raise ValueError('Seed는 0–4294967295 범위입니다.')
                if mode not in CONDITIONS:raise ValueError('지원하지 않는 시나리오')
                t,a,p=simulate(mode,seed);meta.update({'simulated_scenario':mode,'seed':str(seed)});result=analyze(t,a,p,FS,'synthetic',meta,True)
            self.json(result)
        except (ValueError,TypeError,KeyError) as e:self.json({'error':str(e)},400)
        except Exception as e:
            print(f'Analysis error: {e!r}',flush=True);self.json({'error':'분석 오류. 터미널 로그와 입력을 확인하세요.'},500)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8501);parser.add_argument('--no-browser',action='store_true');args=parser.parse_args()
    print('Training and calibrating synthetic-data Isolation Forest...',flush=True);fit_model()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    url=f'http://127.0.0.1:{server.server_port}';print(f'LM-VISION AI: {url}\nCtrl+C to stop.',flush=True)
    if not args.no_browser:threading.Timer(.5,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
