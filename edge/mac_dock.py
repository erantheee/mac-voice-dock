from pathlib import Path
import json,time
import numpy as np
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed
from edge.dsp_pipeline import EdgeVoicePipeline
from edge.rubberband_shifter import _RB_LIB
if not _RB_LIB:
    raise RuntimeError("Rubber Band unavailable")
base=Path(__file__).parent
origin="http://127.0.0.1:8091"
def page(conn,req):
    if req.headers.get("Host")!="127.0.0.1:8091":
        return conn.respond(403,"Local only")
    if req.path=="/stream":return None
    if req.path not in ("/","/mic.js"):return conn.respond(404,"Not found")
    html=req.path=="/"
    res=conn.respond(200,(base/("mac_dock.html" if html else "mic.js")).read_text())
    del res.headers["Content-Type"]
    res.headers["Content-Type"]=("text/html" if html else "text/javascript")+"; charset=utf-8"
    res.headers["Cache-Control"]="no-store"
    res.headers["X-Frame-Options"]="DENY"
    return res
def handle(ws):
    p=EdgeVoicePipeline()
    p.active_slot_id="frost_deathlord"
    p.gender_bank="male"
    roles=list(p._registers)
    try:
        ws.send(json.dumps({"roles":roles}))
        for data in ws:
            if isinstance(data,str):
                if data in roles:
                    p.active_slot_id=data
                    p.gender_bank="male" if data.startswith("man_") else "female"
                elif data in ("dry","wet"):p.set_ic_mode(data=="wet")
                elif data=="laugh":
                    clip=p.active_slot.laugh_clips["belly_laugh"]
                    ws.send((clip*.68).astype("<f4").tobytes())
                continue
            if len(data)!=1920:continue
            x=np.frombuffer(data,dtype="<f4")
            if not np.isfinite(x).all():continue
            y=p.process_block(x)
            ws.send(y.astype("<f4").tobytes())
    except ConnectionClosed:pass
    finally:
        for obj in (p,p.pop_harmony):
            for item in vars(obj).values():
                if hasattr(item,"_state") and hasattr(item,"close"):item.close()
if __name__=="__main__":
    from scipy.signal import lfilter
    with serve(handle,"127.0.0.1",8091,process_request=page,origins=[origin],compression=None,max_size=4096) as svc:
        print(origin,flush=True)
        svc.serve_forever()
