"""Sign in with ChatGPT token-sharing support (stdlib-only OAuth + Responses).

OpenAI preview limitation: docs say function/custom tools should be grouped in
namespaces or supplied through ``additional_tools`` input items. For compatibility
with the neutral provider declaration, this implements plain top-level functions
by default; TOOLS_MODE documents this deliberate default and should change if the
route's accepted syntax is clarified.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

from titan import legacy
from typing import Any, Callable
from http.server import BaseHTTPRequestHandler, HTTPServer

from .llm import INVALID_JSON, LLMError, Reply, ToolCall

AUTH_BASE = "https://auth.openai.com"
API_BASE = "https://api.openai.com/v1"
AUTHORIZE_PATH = "/api/accounts/authorize"
TOKEN_PATH = "/api/accounts/oauth/token"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
TOOLS_MODE = "top_level"
UNUSABLE_REFRESH = {"invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired", "refresh_token_invalidated", "refresh_token_reused"}


def _default_store() -> Path:
    return legacy.home() / "copilot" / "chatgpt.json"

def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()
def _http(url: str, *, data: bytes | None = None, headers: dict[str,str] | None = None, timeout=30):
    req=urllib.request.Request(url,data=data,headers=headers or {},method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req,timeout=timeout) as r: return r.status,r.read()
def _json(url, *, data=None, headers=None, timeout=30):
    status,raw=_http(url,data=data,headers=headers,timeout=timeout)
    try:return json.loads(raw.decode())
    except (ValueError,UnicodeError):raise RuntimeError("server returned invalid JSON") from None

def _form(url, fields, timeout=30):
    try:return _json(url,data=urllib.parse.urlencode(fields).encode(),headers={"Content-Type":"application/x-www-form-urlencoded"},timeout=timeout)
    except urllib.error.HTTPError as e:
        raw=e.read().decode(errors="replace")[:500]
        try: detail=json.loads(raw); code=detail.get("error") or detail.get("error_description") or raw
        except ValueError: code=raw
        raise RuntimeError(str(code)) from None

def _safe_error(exc: Exception) -> str:
    text=str(exc)
    for token in ("access_token","refresh_token","id_token"): text=text.replace(token,"credential")
    return text[:400]

def _verify_id_token(token: str, *, jwks_url: str, issuer: str, client_id: str, nonce: str) -> dict:
    try:
        h,p,s=token.split("."); header=json.loads(_b64d(h)); claims=json.loads(_b64d(p))
        if header.get("alg")!="RS256": raise ValueError("unsupported ID token algorithm")
        keys=_json(jwks_url).get("keys",[]); key=next(k for k in keys if k.get("kid")==header.get("kid") and k.get("kty")=="RSA")
        n=int.from_bytes(_b64d(key["n"]),"big"); e=int.from_bytes(_b64d(key["e"]),"big"); sig=int.from_bytes(_b64d(s),"big")
        k=(n.bit_length()+7)//8; em=pow(sig,e,n).to_bytes(k,"big")
        digest=hashlib.sha256((h+"."+p).encode()).digest(); tail=bytes.fromhex("3031300d060960864801650304020105000420")+digest
        expected=b"\0\1"+b"\xff"*(k-len(tail)-3)+b"\0"+tail
        if em!=expected: raise ValueError("invalid ID token signature")
        aud=claims.get("aud")
        if claims.get("iss")!=issuer or not (aud==client_id or isinstance(aud,list) and client_id in aud): raise ValueError("ID token issuer or audience mismatch")
        if not isinstance(claims.get("exp"),(int,float)) or claims["exp"]<=time.time(): raise ValueError("ID token has expired")
        if claims.get("nonce")!=nonce: raise ValueError("ID token nonce mismatch")
        if not claims.get("sub"): raise ValueError("ID token has no subject")
        return claims
    except Exception as exc: raise ValueError(_safe_error(exc) or "invalid ID token") from None

@dataclass
class Login:
    id: str
    url: str=field(repr=False)
    state: str="pending"
    error: str=""
    _verifier: str=field(default="",repr=False)
    def public(self):
        parts=urllib.parse.urlsplit(self.url)
        params=urllib.parse.parse_qsl(parts.query,keep_blank_values=True)
        safe=urllib.parse.urlunsplit((parts.scheme,parts.netloc,parts.path,urllib.parse.urlencode([(k,v) for k,v in params if k!="id_token_hint"]),parts.fragment))
        return {"login_id":self.id,"state":self.state,"error":self.error,"url":safe}

class ChatGPTAccount:
    def __init__(self, store_path=None, *, auth_base=AUTH_BASE, api_base=API_BASE, http=None):
        self.store_path=Path(store_path) if store_path else _default_store(); self.auth_base=auth_base.rstrip("/"); self.api_base=api_base.rstrip("/"); self.http=http; self._lock=threading.Lock()
    def _read(self):
        try: return json.loads(self.store_path.read_text())
        except (OSError,ValueError):return {}
    def _write(self,data):
        self.store_path.parent.mkdir(parents=True,exist_ok=True); tmp=self.store_path.with_name(self.store_path.name+"."+secrets.token_hex(8)+".tmp")
        fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        try:
            with os.fdopen(fd,"w") as f: json.dump(data,f); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,self.store_path)
            try:os.chmod(self.store_path,0o600)
            except OSError:pass
        finally:
            try:tmp.unlink()
            except OSError:pass
    def _config(self):return _json(self.auth_base+"/.well-known/openid-configuration")
    def status(self):
        d=self._read(); signed=bool(d.get("access_token") and d.get("refresh_token"))
        return {"signed_in":signed,"email":d.get("email",""),"plan_usage_enabled":signed and "chatgpt.tokens.use.direct" in d.get("scopes",[]),"expires_in":max(0,int(d.get("expires_at",0)-time.time())) if signed else 0,"needs_sign_in":bool(d.get("needs_sign_in"))}
    def access_token(self):
        with self._lock:
            d=self._read()
            if d.get("needs_sign_in") or not d.get("refresh_token"):raise LLMError("ChatGPT sign-in required; sign in again")
            if d.get("expires_at",0)-time.time()>=120:return d["access_token"]
            try:
                r=_form(self.auth_base+TOKEN_PATH,{"grant_type":"refresh_token","client_id":d["client_id"],"refresh_token":d["refresh_token"],"resource":self.api_base})
                # the grant is retained when the reply omits `scope`; an absent field must not
                # silently turn plan usage off
                scopes=(r.get("scope") or "").split() or d.get("scopes",[])
                d.update(access_token=r["access_token"],refresh_token=r.get("refresh_token") or d["refresh_token"],expires_at=time.time()+int(r.get("expires_in",0)),scopes=scopes,saved_at=time.time())
                self._write(d);return d["access_token"]
            except Exception as exc:
                err=_safe_error(exc)
                # match the raw message: sanitising rewrites the word `refresh_token`, which is
                # part of several of the codes that mean "sign in again"
                if any(code in str(exc) for code in UNUSABLE_REFRESH):
                    d.update(needs_sign_in=True,access_token="",refresh_token="",id_token="");self._write(d)
                    raise LLMError("ChatGPT refresh token is unusable; sign in again") from None
                raise LLMError("ChatGPT token refresh failed: "+err) from None
    def list_models(self):
        token=self.access_token()
        try:data=_json(self.api_base+"/models",headers={"Authorization":"Bearer "+token},timeout=30)
        except Exception as exc:raise LLMError("could not list ChatGPT models: "+_safe_error(exc)) from None
        return [{"slug":m["slug"],"display_name":m["display_name"]} for m in data.get("models",[]) if m.get("visibility")=="list"]
    def sign_out(self):
        with self._lock:
            d=self._read(); token=d.get("refresh_token",""); revoked=False
            if token:
                try:
                    cfg=self._config(); _http(cfg["revocation_endpoint"],data=urllib.parse.urlencode({"token":token,"token_type_hint":"refresh_token","client_id":d.get("client_id","")}).encode(),headers={"Content-Type":"application/x-www-form-urlencoded"});revoked=True
                except Exception:revoked=False
            for k in ("access_token","refresh_token","id_token"):d.pop(k,None)
            d["needs_sign_in"]=False;self._write(d)
            return {"revoked":revoked}

def start_chatgpt_login(account, *, on_connected, open_browser=webbrowser.open, timeout=300):
    old=account._read(); first=not bool(old.get("client_id")); host=old.get("ext_agent_host_id") or "urn:uuid:"+str(__import__("uuid").uuid4())
    if host != old.get("ext_agent_host_id"):
        account._write({**old,"ext_agent_host_id":host})
    state=secrets.token_urlsafe(24);nonce=secrets.token_urlsafe(24);verifier=_b64e(secrets.token_bytes(32));challenge=_b64e(hashlib.sha256(verifier.encode()).digest())
    server_holder={}; outcome={}; done=threading.Event(); port=1455
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_GET(self):
            u=urllib.parse.urlsplit(self.path); q=urllib.parse.parse_qs(u.query)
            if u.path!="/auth/callback":self.send_error(404);return
            if (q.get("state") or [""])[0]!=state:
                self.send_response(400);self.end_headers();return
            if (q.get("error") or [""])[0]:outcome["error"]=(q["error"][0]);done.set()
            else:
                code=(q.get("code") or [""])[0]; issued=(q.get("client_id") or [""])[0]
                if first and not issued:outcome["error"]="new registration callback omitted issued client_id"
                elif not first and issued and issued!=old["client_id"]:outcome["error"]="callback client_id differs from selected registration"
                elif not code:outcome["error"]="callback did not contain an authorization code"
                else:outcome.update(code=code,client_id=issued or old["client_id"])
                done.set()
            self.send_response(200);self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(b"Sign-in complete. Return to TITAN.")
    try: server=HTTPServer(("127.0.0.1",port),Handler)
    except OSError:server=HTTPServer(("127.0.0.1",0),Handler)
    uri=f"http://127.0.0.1:{server.server_port}/auth/callback";server_holder["s"]=server
    params={"client_id":"dynamic_agent_client" if first else old["client_id"],"ext_agent_host_id":host,"response_type":"code","redirect_uri":uri,"scope":SCOPES,"resource":account.api_base,"state":state,"nonce":nonce,"code_challenge_method":"S256","code_challenge":challenge}
    if first:params["agent_name_hint"]="TITAN"
    else:
        if old.get("id_token"):params["id_token_hint"]=old["id_token"]
        if old.get("email"):params["login_hint"]=old["email"]
    url=account.auth_base+AUTHORIZE_PATH+"?"+urllib.parse.urlencode(params);login=Login(secrets.token_hex(6),url,_verifier=verifier);login._test_verifier=verifier
    def run():
        server.timeout=.2; deadline=time.monotonic()+timeout
        try:
            while not done.is_set() and time.monotonic()<deadline:server.handle_request()
        finally:server.server_close()
        if not done.is_set():login.state="expired";login.error="sign-in timed out";return
        if outcome.get("error"):
            login.state="failed";login.error=outcome["error"];return
        try:
            client=outcome["client_id"]; form={"grant_type":"authorization_code","client_id":client,"code":outcome["code"],"code_verifier":verifier,"redirect_uri":uri,"resource":account.api_base}
            tokens=_form(account.auth_base+TOKEN_PATH,form);cfg=account._config();claims=_verify_id_token(tokens["id_token"],jwks_url=cfg["jwks_uri"],issuer=cfg["issuer"],client_id=client,nonce=nonce)
            if not first and claims["sub"]!=old.get("subject"):raise ValueError("ID token identity differs from selected account")
            scopes=(tokens.get("scope") or "").split(); now=time.time()
            record={"email":claims.get("email",old.get("email","")),"issuer":claims["iss"],"subject":claims["sub"],"client_id":client,"ext_agent_host_id":host,"id_token":tokens["id_token"],"access_token":tokens["access_token"],"refresh_token":tokens.get("refresh_token",""),"scopes":scopes,"expires_at":now+int(tokens.get("expires_in",0)),"saved_at":now,"needs_sign_in":False}
            account._write(record)
            # `connected` means the copilot has its model, so it is published after `on_connected`, not before: a panel
            # polling in between would otherwise see an account with nothing behind it. A callback that fails has
            # already marked the attempt failed.
            try:on_connected()
            except Exception:pass
            if login.state=="pending":login.state="connected"
        except Exception as exc:login.state="failed";login.error=_safe_error(exc)
    threading.Thread(target=run,daemon=True,name="chatgpt-login").start()
    try:open_browser(url)
    except Exception:pass
    return login

class ResponsesProvider:
    name="chatgpt"
    def __init__(self,account,model):self.account=account;self.model=model;self.timeout=120.0
    def complete(self,system:str,messages:list[dict],tools:list[dict])->Reply:
        status=self.account.status()
        if not status["signed_in"] or not status["plan_usage_enabled"]:raise LLMError("ChatGPT plan usage is disabled; authorize chatgpt.tokens.use.direct before inference")
        token=self.account.access_token(); inp=[]
        for m in messages:
            role=m.get("role")
            if role=="user":inp.append({"role":"user","content":m.get("content","")})
            elif role=="assistant":
                if m.get("content"):inp.append({"role":"assistant","content":m["content"]})
                for c in m.get("tool_calls") or []:inp.append({"type":"function_call","call_id":c["id"],"name":c["name"],"arguments":json.dumps(c["arguments"])})
            elif role=="tool":inp.append({"type":"function_call_output","call_id":m["tool_call_id"],"output":m.get("content","")})
        body={"model":self.model,"instructions":system,"input":inp,"store":False,"stream":True}
        if tools:body["tools"]=[{"type":"function","name":t["name"],"description":t["description"],"parameters":t["input_schema"]} for t in tools]
        req=urllib.request.Request(self.account.api_base+"/responses",data=json.dumps(body).encode(),method="POST",headers={"Content-Type":"application/json","Authorization":"Bearer "+token})
        text="";calls=[];usage={"input":0,"output":0};completed=False
        try:
            with urllib.request.urlopen(req,timeout=self.timeout) as r:
                for raw in r:
                    line=raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):continue
                    payload=line[5:].strip()
                    if payload=="[DONE]":continue
                    try:event=json.loads(payload)
                    except ValueError:continue
                    typ=event.get("type")
                    if typ=="response.output_text.delta":text+=event.get("delta","")
                    elif typ=="response.output_item.done":
                        item=event.get("item",{})
                        if item.get("type")=="function_call":
                            rawargs=item.get("arguments","")
                            try:args=json.loads(rawargs);args=args if isinstance(args,dict) else {INVALID_JSON:str(rawargs)[:500]}
                            except ValueError:args={INVALID_JSON:str(rawargs)[:500]}
                            calls.append(ToolCall(item.get("call_id",item.get("id","")),item.get("name",""),args))
                    elif typ=="response.completed":
                        completed=True;u=(event.get("response") or {}).get("usage") or {};usage={"input":u.get("input_tokens",0),"output":u.get("output_tokens",0)}
                    elif typ=="response.incomplete":raise LLMError("ChatGPT response.incomplete: inference did not complete")
                    elif typ=="response.failed":
                        err=((event.get("response") or {}).get("error") or {});code=err.get("code","unknown_error"); hints={"subscription_sharing_usage_limit_exceeded":"Pause plan usage and check ChatGPT Usage.","subscription_sharing_usage_unavailable":"Usage is temporarily unavailable.","subscription_sharing_user_not_eligible":"The selected account is not eligible for plan usage.","subscription_sharing_unsupported_capability":"The request uses an unsupported capability.","subscription_sharing_route_not_supported":"This route is not supported.","chatpass_v2_scope_not_authorized":"The permission context is not authorized.","chatpass_v2_invalid_authorization_context":"The permission context is invalid."};raise LLMError(f"{code}: {hints.get(code,'ChatGPT inference failed.')}")
        except urllib.error.HTTPError as exc:
            detail=exc.read().decode(errors="replace")[:500].replace(token,"[REDACTED]")
            try:d=json.loads(detail);detail=d.get("detail",detail)
            except ValueError:pass
            raise LLMError(f"ChatGPT HTTP {exc.code}: {detail}") from None
        except (urllib.error.URLError,TimeoutError,OSError) as exc:raise LLMError("ChatGPT request failed: "+_safe_error(exc)) from None
        if not completed:raise LLMError("ChatGPT stream ended without response.completed")
        return Reply(text=text,tool_calls=calls,stop_reason="completed",usage=usage)
