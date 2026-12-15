import sys,pathlib,shlex,uuid,json,asyncio,time,dataclasses
sys.path.insert(0,"/home/j/Andrew/deploy/current")
from andrew_runtime.runtime_tool_intent import RuntimeToolIntentDispatcher
from andrew_runtime import dmp
env={}
for name in ["runtime-dmp.env","runtime-tool.env","runtime-dmp-clean-866b4af.env"]:
 for line in pathlib.Path("/etc/andrew",name).read_text().splitlines():
  if line.strip() and not line.lstrip().startswith("#") and "=" in line:
   k,v=line.split("=",1);env[k.strip()]=" ".join(shlex.split(v))
dispatcher=dataclasses.replace(RuntimeToolIntentDispatcher.from_environment(env),timeout_seconds=60)
async def call(text,context):
 cmd=dmp.make_command("conversation.probe",source="runtime-tool",destination="runtime",request_id="combined-engine-"+uuid.uuid4().hex,payload={"text":text,"context":context})
 t=time.monotonic()
 for attempt in range(180):
  result=await dispatcher._dispatch_async(cmd,expected_name="conversation.probe.result")
  if result.get("status") not in {"dmp_unavailable","unknown_department","probe_unavailable"}:break
  await asyncio.sleep(2)
 print(json.dumps({"elapsed":time.monotonic()-t,"result":result}),flush=True)
 assert result.get("ok"),result
 return result
async def main():
 await call("Reply with exactly: cedar lantern",[])
 await call("What was the temporary phrase? Reply with only that phrase.",[{"role":"operator","body":"The temporary phrase is cedar lantern."},{"role":"assistant","body":"cedar lantern"}])
 await call("What is 19 plus 23? Reply with only the number.",[])
asyncio.run(main())
