import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from workload.prepare import extract
from workload.trace import sha, validate
from workload.replay import replay


def row(i=0,arrival=0.001):
    return dict(request_id=i,prompt='hi',prompt_token_ids=[1,2],input_token_length=2,
                source_file='data/f.parquet',source_row=i,source_record_id='hash',preprocess_version='test',
                output_token_length=2,max_new_tokens=2,arrival_time_s=arrival,
                interarrival_time_s=arrival,arrival_rate_rps=1,dataset_revision='test')


class ExtractionTests(unittest.TestCase):
    def test_history_stops_at_last_user(self):
        messages=[dict(role=r,content=c) for r,c in [('user','one'),('assistant','answer'),('user','two'),('assistant','target')]]
        (history,reference),error=extract(messages)
        self.assertIsNone(error); self.assertEqual(len(history),3); self.assertEqual(reference,'target')
        self.assertNotIn('target',[x['content'] for x in history])

    def test_empty_history_not_silently_removed(self):
        self.assertEqual(extract([{'role':'user','content':''}])[1],'empty_or_nontext_message')

    def test_missing_reference(self):
        self.assertEqual(extract([{'role':'user','content':'hi'}])[1],'no_reference')

    def test_tool_rejected(self):
        self.assertEqual(extract([{'role':'tool','content':'hi'}])[1],'unsupported_role')


class ValidationTests(unittest.TestCase):
    def test_tamper_time_and_context(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); trace=d/'requests.jsonl'
            m=dict(schema_version=1,trace_file=trace.name,count=1,max_input=4,max_output=4,max_context=4,
                   rate_rps=1,dataset_revision='test',preprocess_version='test',source_files=[{'path':'data/f.parquet'}])
            def write(r):
                trace.write_text(json.dumps(r)+'\n'); m['trace_sha256']=sha(trace)
                (d/'manifest.json').write_text(json.dumps(m))
            write(row()); self.assertEqual(validate(d)['validated_requests'],1)
            trace.write_text('tamper')
            with self.assertRaisesRegex(ValueError,'checksum'): validate(d)
            r=row(); r['arrival_time_s']=float('nan'); write(r)
            with self.assertRaisesRegex(ValueError,'arrival'): validate(d)
            r=row(); r['max_new_tokens']=r['output_token_length']=3; write(r)
            with self.assertRaisesRegex(ValueError,'overflow'): validate(d)


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_controller_phase_metrics(self):
        results=[]
        class Engine:
            request_lifetime_events={0:[SimpleNamespace(event_type='issued',timestamp=1.0),
                SimpleNamespace(event_type='context_begin',timestamp=1.2),
                SimpleNamespace(event_type='context_end',timestamp=1.5)]}
            async def generate(self,**kw): yield SimpleNamespace(is_finished=True)
        await replay(Engine(),[row()],lambda **kw:kw,results.append)
        self.assertAlmostEqual(results[0]['prefill_queue_s'],.2)
        self.assertAlmostEqual(results[0]['prefill_s'],.3)
        self.assertIsNone(results[0]['kv_transfer_s'])

    async def test_open_loop_and_token_contract(self):
        active=0; peak=0; captured=[]; results=[]
        class Engine:
            request_lifetime_events={0:[],1:[]}
            async def generate(self,**kw):
                nonlocal active,peak
                captured.append(kw); active+=1; peak=max(peak,active)
                await asyncio.sleep(.02)
                yield SimpleNamespace(is_finished=False)
                yield SimpleNamespace(is_finished=True)
                active-=1
        await replay(Engine(),[row(0,.001),row(1,.002)],lambda **kw:kw,results.append)
        self.assertEqual(peak,2)
        self.assertEqual(captured[0]['prompt_token_ids'],[1,2])
        self.assertEqual(captured[0]['sampling_params']['max_tokens'],2)
        self.assertEqual(len(results),2); self.assertTrue(all(x['status']=='ok' for x in results))
        self.assertEqual(Engine.request_lifetime_events,{})

    async def test_timeout_even_if_engine_swallows_cancel(self):
        results=[]
        class Engine:
            async def generate(self,**kw):
                try: await asyncio.sleep(10)
                except asyncio.CancelledError: return
                yield SimpleNamespace(is_finished=True)
        with self.assertRaises(TimeoutError):
            await replay(Engine(),[row()],lambda **kw:kw,results.append,timeout_s=.01)
        self.assertEqual(results[0]['status'],'error')

    async def test_overload_is_not_silent_throttling(self):
        class Engine:
            async def generate(self,**kw):
                await asyncio.sleep(10)
                yield SimpleNamespace(is_finished=True)
        with self.assertRaisesRegex(RuntimeError,'Pending limit'):
            await replay(Engine(),[row(0,.001),row(1,.002)],lambda **kw:kw,lambda x:None,max_pending=1)

    async def test_incomplete_output_is_failure(self):
        class Engine:
            async def generate(self,**kw): yield SimpleNamespace(is_finished=False)
        with self.assertRaisesRegex(RuntimeError,'Incomplete'):
            await replay(Engine(),[row()],lambda **kw:kw,lambda x:None)


if __name__=='__main__': unittest.main()
