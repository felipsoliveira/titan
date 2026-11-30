import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from titan.copilot.chatgpt import ChatGPTAccount, ResponsesProvider, start_chatgpt_login
from titan.copilot.llm import LLMError, INVALID_JSON

N = int("ab21be541384b06c16e229dc18cbfde17d5563b7653093c646acf48f17a45ee03483afb7d2e2153af72d7fb28945a9f02c47b2ec2d6ea76610a31fae20e289380b569e16775d1ef3134e7dd625784a1a6a2124053c1ec37a1feed2da426fdb3c7a52b697eade3a9fb50f422150e3a50b653f1847ea7efc26f74e0fb3be7e4655f4b40edb263fe6114ba3cc664c29bb167b4f5546c58c814260d95e800aaaf6b591f251d94fc151fc69b2959c86a593ee054f3eda190c438660cfd4fb8f64747a61f86f57a5a505c4b5ac3c0d4846ef186c5d7ab19fafc714e22d6b12d1d9f116aa02e3d9088714132b288c18766bb0f7ce570ee2cbac65ca6158a922df511457", 16)
D = int("8332c77c25caa086fdb43e6b63076188b251f8b4ed7b248fea3746f73d24e327f89acce89d607eee49fa33e068a563f7a1bb064d5337765725822a13915a9be0bfb0945a9d00636defeb4946184bf463f3e19c7ff6eb8ee9ddf976e5a5f1a39ee618ebabe480a36935a2910c81bb45194b71e7e79abbe80ce7a48d1d3c7a0ae92bfa34be3eee0d40fdb5a528b58867837ac32d4fd2b0b88c93bacc62d7afd9b166dc2f2cf7eaae9d940d34cfd8fde91875d1de34472c8b0c9bb4b59fff9b463cbae0502cbb74dab61a8001075d1b45baeda0e55d70d2aa87e66faf218f9597e071e24c8c3dea3fdb19454de0c05645b6348c68a9bf0e23d080606265c36f7e61", 16)
E = 65537

def b64(b): return base64.urlsafe_b64encode(b).rstrip(b"=").decode()
def jwt(payload, alg="RS256", bad=False):
    h=b64(json.dumps({"alg":alg,"kid":"test"},separators=(",",":")).encode()); p=b64(json.dumps(payload,separators=(",",":")).encode()); msg=(h+"."+p).encode()
    if alg == "none": return h+"."+p+"."
    digest=hashlib.sha256(msg).digest(); t=bytes.fromhex("3031300d060960864801650304020105000420")+digest
    size=(N.bit_length()+7)//8; em=b"\0\1"+b"\xff"*(size-len(t)-3)+b"\0"+t
    sig=pow(int.from_bytes(em,"big"),D,N).to_bytes(size,"big")
    if bad: sig=b"\0"*size
    return h+"."+p+"."+b64(sig)

class Stub:
    def __init__(self):
        self.records=[]; self.exchange=[]; self.refreshes=0; self.revoked=[]; self.token_behavior={}; self.sse=None
        owner=self
        class H(BaseHTTPRequestHandler):
            def log_message(self,*a): pass
            def send(self,status,body=b"",ctype="application/json"):
                self.send_response(status); self.send_header("Content-Type",ctype); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
            def do_GET(self):
                if self.path=="/.well-known/openid-configuration": self.send(200,json.dumps({"issuer":owner.base,"jwks_uri":owner.base+"/jwks","revocation_endpoint":owner.base+"/revoke"}).encode())
                elif self.path=="/jwks":
                    import base64 as b64m
                    self.send(200,json.dumps({"keys":[{"kty":"RSA","kid":"test","use":"sig","alg":"RS256","n":b64m.urlsafe_b64encode(N.to_bytes((N.bit_length()+7)//8,"big")).rstrip(b"=").decode(),"e":b64m.urlsafe_b64encode(E.to_bytes(3,"big")).rstrip(b"=").decode()}]}).encode())
                elif self.path=="/models": self.send(200,json.dumps({"models":[{"slug":"m1","display_name":"Model 1","visibility":"list"},{"slug":"m2","display_name":"Hidden","visibility":"hidden"}]}).encode())
                else:self.send(404,b"{}")
            def do_POST(self):
                raw=self.rfile.read(int(self.headers.get("Content-Length",0)))
                if self.path.endswith("/oauth/token"):
                    form=urllib.parse.parse_qs(raw.decode()); owner.exchange.append(form)
                    if form.get("grant_type")==["refresh_token"]:
                        owner.refreshes+=1
                        if owner.token_behavior.get("refresh_error"):
                            self.send(400,json.dumps({"error":owner.token_behavior["refresh_error"]}).encode());return
                        old=form.get("refresh_token",[""])[0]
                        reply=owner.token_response("access-new","refresh-new",["openid","email","chatgpt.tokens.use.direct"])
                        if owner.token_behavior.get("refresh_no_scope"): reply.pop("scope")
                        self.send(200,json.dumps(reply).encode());return
                    code=form.get("code",[""])[0]
                    payload=owner.token_behavior.get("payload") or owner.payload()
                    scope=owner.token_behavior.get("scope","openid profile email offline_access resource.invoke chatgpt.tokens.use.direct")
                    self.send(200,json.dumps({"id_token":jwt(payload,owner.token_behavior.get("alg","RS256"),owner.token_behavior.get("bad_sig",False)),"access_token":"access-secret","refresh_token":"refresh-secret","expires_in":3600,"scope":scope}).encode())
                elif self.path=="/revoke":
                    owner.revoked.append(urllib.parse.parse_qs(raw.decode()));self.send(200,b"")
                elif self.path=="/responses":
                    owner.records.append((json.loads(raw),self.headers.get("Authorization")))
                    body=owner.sse or "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":3,\"output_tokens\":2}}}\n\n"
                    self.send(200,body.encode(),"text/event-stream")
                else:self.send(404,b"{}")
        self.server=ThreadingHTTPServer(("127.0.0.1",0),H); self.base=f"http://127.0.0.1:{self.server.server_port}"
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def close(self):self.server.shutdown();self.server.server_close()
    def payload(self,client="oaiapp_test",nonce=None,exp=None):
        return {"iss":self.base,"aud":client,"sub":"subject-1","email":"a@example.test","nonce":nonce or getattr(self,"nonce",""),"exp":exp or int(time.time())+3600}
    def token_response(self,a,r,scopes):return {"access_token":a,"refresh_token":r,"expires_in":3600,"scope":" ".join(scopes),"id_token":jwt(self.payload())}

@pytest.fixture
def stub():
    s=Stub(); yield s; s.close()

def connected_account(tmp_path, stub):
    p=tmp_path/"chatgpt.json"
    p.write_text(json.dumps({"email":"a@example.test","issuer":stub.base,"subject":"subject-1","client_id":"oaiapp_test","ext_agent_host_id":"urn:uuid:abc","id_token":"id-secret","access_token":"access-secret","refresh_token":"refresh-secret","scopes":["chatgpt.tokens.use.direct"],"expires_at":time.time()+3600,"saved_at":time.time()}));p.chmod(0o600)
    return ChatGPTAccount(p, auth_base=stub.base, api_base=stub.base)

def test_login_pkce_registration_exchange_and_secret_redaction(tmp_path,stub):
    account=ChatGPTAccount(tmp_path/"new.json",auth_base=stub.base,api_base=stub.base); stub.token_behavior["payload"]=stub.payload(nonce="x")
    login=start_chatgpt_login(account,on_connected=lambda:None,open_browser=lambda u:None,timeout=5)
    q=urllib.parse.parse_qs(urllib.parse.urlparse(login.url).query)
    assert q["client_id"]==["dynamic_agent_client"] and q["agent_name_hint"]==["TITAN"]
    assert urllib.parse.urlparse(q["redirect_uri"][0]).path=="/auth/callback"
    assert q["redirect_uri"][0].startswith("http://127.0.0.1:") and q["code_challenge_method"]==["S256"]
    stub.nonce=q["nonce"][0]; stub.token_behavior["payload"]=stub.payload(nonce=stub.nonce)
    verifier=login._test_verifier
    assert q["code_challenge"]==[b64(hashlib.sha256(verifier.encode()).digest())]
    urllib.request.urlopen(f"{q['redirect_uri'][0]}?code=abc&state={q['state'][0]}&client_id=oaiapp_test").read()
    for _ in range(100):
        if login.state!="pending":break
        time.sleep(.02)
    assert login.state=="connected" and stub.exchange[0]["code_verifier"]==[verifier]
    assert (tmp_path/"new.json").stat().st_mode & 0o777==0o600
    status=account.status(); public=login.public()
    serialized=json.dumps([status,public]); assert all(t not in serialized for t in ("access-secret","refresh-secret","id-secret"))

def test_wrong_state_keeps_listener_then_correct_callback(stub,tmp_path):
    account=ChatGPTAccount(tmp_path/"a.json",auth_base=stub.base,api_base=stub.base); login=start_chatgpt_login(account,on_connected=lambda:None,open_browser=lambda u:None,timeout=4)
    q=urllib.parse.parse_qs(urllib.parse.urlparse(login.url).query);stub.nonce=q["nonce"][0];stub.token_behavior["payload"]=stub.payload(nonce=stub.nonce)
    try:urllib.request.urlopen(q["redirect_uri"][0]+"?code=bad&state=no&client_id=oaiapp_test").read()
    except urllib.error.HTTPError as exc:assert exc.code==400
    assert not stub.exchange
    urllib.request.urlopen(q["redirect_uri"][0]+f"?code=ok&state={q['state'][0]}&client_id=oaiapp_test").read()
    for _ in range(100):
        if login.state!="pending":break
        time.sleep(.02)
    assert login.state=="connected" and len(stub.exchange)==1

def test_scopes_models_refresh_serialization_and_signout(tmp_path,stub):
    account=connected_account(tmp_path,stub); assert account.list_models()==[{"slug":"m1","display_name":"Model 1"}]
    calls=[]; threads=[threading.Thread(target=lambda:calls.append(account.access_token())) for _ in range(8)]
    for t in threads:t.start()
    for t in threads:t.join()
    assert len(set(calls))==1 and stub.refreshes==0
    data=json.loads((tmp_path/"chatgpt.json").read_text());data["expires_at"]=time.time()-1;(tmp_path/"chatgpt.json").write_text(json.dumps(data))
    calls=[];threads=[threading.Thread(target=lambda:calls.append(account.access_token())) for _ in range(8)]
    for t in threads:t.start()
    for t in threads:t.join()
    assert len(set(calls))==1 and stub.refreshes==1
    result=account.sign_out();assert result=={"revoked":True} and stub.revoked and not account.status()["signed_in"]

def test_refresh_invalid_grant_preserves_client_and_clears_tokens(tmp_path,stub):
    account=connected_account(tmp_path,stub);data=json.loads((tmp_path/"chatgpt.json").read_text());data["expires_at"]=0;(tmp_path/"chatgpt.json").write_text(json.dumps(data));stub.token_behavior["refresh_error"]="invalid_grant"
    with pytest.raises(LLMError,match="sign in"):account.access_token()
    saved=json.loads((tmp_path/"chatgpt.json").read_text());assert saved["client_id"]=="oaiapp_test" and not saved.get("refresh_token") and account.status()["needs_sign_in"]

def test_responses_translation_and_sse(stub,tmp_path):
    account=connected_account(tmp_path,stub);provider=ResponsesProvider(account,"m1")
    reply=provider.complete("system prompt",[{"role":"user","content":"q"},{"role":"assistant","content":"thinking","tool_calls":[{"id":"c1","name":"f","arguments":{"a":1}}]},{"role":"tool","tool_call_id":"c1","name":"f","content":"done"}],[{"name":"f","description":"function","input_schema":{"type":"object"}}])
    body,auth=stub.records[-1];assert auth=="Bearer access-secret" and body["store"] is False and body["stream"] is True and body["instructions"]=="system prompt"
    assert body["input"]==[{"role":"user","content":"q"},{"role":"assistant","content":"thinking"},{"type":"function_call","call_id":"c1","name":"f","arguments":"{\"a\": 1}"},{"type":"function_call_output","call_id":"c1","output":"done"}]
    assert not ({"max_output_tokens","temperature","previous_response_id","metadata","user"}&set(body))
    assert reply.text=="hello" and reply.usage=={"input":3,"output":2}

def test_plan_usage_disabled_and_sse_failure_cutoff_redaction(stub,tmp_path):
    account=connected_account(tmp_path,stub);data=json.loads((tmp_path/"chatgpt.json").read_text());data["scopes"]=[];(tmp_path/"chatgpt.json").write_text(json.dumps(data))
    assert account.status()["plan_usage_enabled"] is False
    with pytest.raises(LLMError):ResponsesProvider(account,"m").complete("",[],[])
    data["scopes"]=["chatgpt.tokens.use.direct"];(tmp_path/"chatgpt.json").write_text(json.dumps(data))
    stub.sse='event: response.failed\ndata: {"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_limit_exceeded"}}}\n\n'
    with pytest.raises(LLMError,match="subscription_sharing_usage_limit_exceeded"):ResponsesProvider(account,"m").complete("",[],[])
    stub.sse='event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"x"}\n\n'
    with pytest.raises(LLMError,match="completed"):ResponsesProvider(account,"m").complete("",[],[])

@pytest.mark.parametrize("kind",["bad_sig","none","aud","nonce","expired"])
def test_invalid_id_tokens_fail_without_saving(tmp_path,stub,kind):
    account=ChatGPTAccount(tmp_path/"bad.json",auth_base=stub.base,api_base=stub.base)
    login=start_chatgpt_login(account,on_connected=lambda:None,open_browser=lambda u:None,timeout=4)
    q=urllib.parse.parse_qs(urllib.parse.urlparse(login.url).query);stub.nonce=q["nonce"][0]
    payload=stub.payload(nonce=stub.nonce)
    if kind=="aud":payload["aud"]="not-issued-client"
    elif kind=="nonce":payload["nonce"]="wrong"
    elif kind=="expired":payload["exp"]=int(time.time())-60
    stub.token_behavior["payload"]=payload
    if kind=="bad_sig":stub.token_behavior["bad_sig"]=True
    if kind=="none":stub.token_behavior["alg"]="none"
    urllib.request.urlopen(q["redirect_uri"][0]+f"?code=x&state={q['state'][0]}&client_id=oaiapp_test").read()
    for _ in range(150):
        if login.state!="pending":break
        time.sleep(.02)
    assert login.state=="failed" and not account.status()["signed_in"]
    assert "access-secret" not in json.dumps(login.public())

def test_denied_and_missing_issued_client_id_do_not_exchange(tmp_path,stub):
    account=ChatGPTAccount(tmp_path/"denied.json",auth_base=stub.base,api_base=stub.base)
    login=start_chatgpt_login(account,on_connected=lambda:None,open_browser=lambda u:None,timeout=4)
    q=urllib.parse.parse_qs(urllib.parse.urlparse(login.url).query)
    urllib.request.urlopen(q["redirect_uri"][0]+f"?error=access_denied&state={q['state'][0]}").read()
    for _ in range(100):
        if login.state!="pending":break
        time.sleep(.02)
    assert login.state=="failed" and not stub.exchange
    account2=ChatGPTAccount(tmp_path/"missing.json",auth_base=stub.base,api_base=stub.base)
    login2=start_chatgpt_login(account2,on_connected=lambda:None,open_browser=lambda u:None,timeout=4)
    q2=urllib.parse.parse_qs(urllib.parse.urlparse(login2.url).query)
    urllib.request.urlopen(q2["redirect_uri"][0]+f"?code=x&state={q2['state'][0]}").read()
    for _ in range(100):
        if login2.state!="pending":break
        time.sleep(.02)
    assert login2.state=="failed" and not stub.exchange



def _expire(tmp_path):
    path=tmp_path/"chatgpt.json"; data=json.loads(path.read_text()); data["expires_at"]=0; path.write_text(json.dumps(data))


@pytest.mark.parametrize("code",["invalid_refresh_token","refresh_token_expired","refresh_token_invalidated","refresh_token_reused","token_expired"])
def test_every_code_that_means_sign_in_again_is_recognised(tmp_path,stub,code):
    """The sanitiser rewrites the word `refresh_token`; matching must happen before it."""
    account=connected_account(tmp_path,stub); _expire(tmp_path); stub.token_behavior["refresh_error"]=code
    with pytest.raises(LLMError,match="sign in"): account.access_token()
    assert account.status()["needs_sign_in"]


def test_a_refresh_reply_without_scope_keeps_plan_usage_enabled(tmp_path,stub):
    account=connected_account(tmp_path,stub); _expire(tmp_path); stub.token_behavior["refresh_no_scope"]=True
    account.access_token()
    assert account.status()["plan_usage_enabled"] is True
    assert json.loads((tmp_path/"chatgpt.json").read_text())["scopes"]==["chatgpt.tokens.use.direct"]


def test_a_temporary_failure_does_not_erase_the_credentials(tmp_path,stub):
    account=connected_account(tmp_path,stub); _expire(tmp_path); stub.token_behavior["refresh_error"]="temporarily_unavailable"
    with pytest.raises(LLMError,match="refresh failed"): account.access_token()
    assert json.loads((tmp_path/"chatgpt.json").read_text())["refresh_token"]=="refresh-secret"
    assert not account.status()["needs_sign_in"]
