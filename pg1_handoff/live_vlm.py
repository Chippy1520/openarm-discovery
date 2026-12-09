"""Ground one initial survey via a loopback Qwen llama.cpp server (no internet fallback)."""
import base64
import io
import json
from http.client import HTTPConnection
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .vlm import MODEL, candidates


def ground(rgb, depth, request, port):
    if request not in ('red','blue') or rgb.shape!=(360,640,3) or depth.shape!=(360,640):
        raise ValueError('expected 640x360 RGB-D and an operator color request')
    no=np.zeros(4,dtype=np.float32); order=candidates(rgb,depth,0)
    if len(order)!=2: return no,'missing_candidates'
    im=Image.fromarray(rgb); canvas=Image.new('RGB',(640,496),(32,34,40)); canvas.paste(im); draw=ImageDraw.Draw(canvas)
    for i,uv in enumerate(order):
        x,y=(uv*[640,360]).astype(int); label='AB'[i]
        canvas.paste(im.crop((x-18,y-18,x+18,y+18)).resize((112,112),Image.Resampling.NEAREST),(i*300+90,372))
        draw.text((i*300+42,392),label,fill='white',font=ImageFont.truetype('DejaVuSans.ttf',34)); draw.rectangle((x-16,y-16,x+16,y+16),outline='white')
        draw.text((x-17,y-38),label,fill='white',stroke_width=2,stroke_fill='black',font=ImageFont.truetype('DejaVuSans.ttf',19))
    b=io.BytesIO(); canvas.save(b,'PNG'); prompt=f'For the instruction "Pack the {request} cube", identify the matching item in this image. At the bottom are magnified views: left is A; right is B. Which label shows the {request} cube? Output its letter only, or N if neither. Do not choose by position.'
    parts=[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()}},{'type':'text','text':prompt}]
    body=dict(model=MODEL,messages=[dict(role='user',content=parts)],max_tokens=8,temperature=0,grammar='root ::= [ABN]',seed=1)
    conn=HTTPConnection('127.0.0.1',port,timeout=90)
    try:
        conn.request('POST','/v1/chat/completions',json.dumps(body),{'Content-Type':'application/json'}); resp=conn.getresponse()
        if resp.status!=200: return no,'server_rejected'
        row=json.loads(resp.read(65536)); choice=row['choices'][0]; label=choice['message']['content'].strip()
        if row['model']!=MODEL or choice['finish_reason']!='stop' or label not in ('A','B'): return no,'abstained'
    finally: conn.close()
    u,v=order['AB'.index(label)]; z=depth[int(v*360),int(u*640)]
    return (np.array([u,v,z*.001,1],'f4'),'real_qwen') if z else (no,'invalid_depth')
