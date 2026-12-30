"""Open-loop replay, with injected engine/sampling factory for CPU contract tests."""
import asyncio
import time


async def replay(engine, rows, sampling_factory, emit, *, timeout_s=180, max_pending=4096,
                 clock=time.perf_counter, sleep=asyncio.sleep):
    if timeout_s<=0 or max_pending<1: raise ValueError('Invalid replay limits')
    start=clock(); pending=set()
    async def one(row):
        sent=clock(); timestamps=[]; finished=False
        async def consume():
            nonlocal finished
            async for out in engine.generate(prompt=row['prompt'],prompt_token_ids=row['prompt_token_ids'],
                    sampling_params=sampling_factory(temperature=0,max_tokens=row['max_new_tokens']),
                    request_id=row['request_id']):
                timestamps.append(clock())
                finished=out.is_finished
        task=asyncio.create_task(consume())
        try:
            done,_=await asyncio.wait([task],timeout=timeout_s)
            if not done: raise TimeoutError(f"Request {row['request_id']} timed out")
            await task
            if not timestamps or not finished: raise RuntimeError('Incomplete generation')
            result={'request_id':row['request_id'],'status':'ok','planned_arrival_s':row['arrival_time_s'],
                    'dispatch_s':sent-start,'dispatch_lag_s':sent-start-row['arrival_time_s'],
                    'input_tokens':row['input_token_length'],'output_tokens':len(timestamps),
                    'ttft_s':timestamps[0]-sent,'e2e_s':timestamps[-1]-sent,
                    'tpot_s':(timestamps[-1]-timestamps[0])/(len(timestamps)-1) if len(timestamps)>1 else None}
            if hasattr(engine,'get_and_pop_request_lifetime_events'):
                events=engine.get_and_pop_request_lifetime_events(row['request_id'])
            elif hasattr(engine,'request_lifetime_events'):
                events=engine.request_lifetime_events.pop(row['request_id'])
            else:
                events=[]
            result['lifetime_events']=[{'event_type':str(e.event_type),'timestamp':e.timestamp} for e in events]
            first={}
            for event in result['lifetime_events']:
                first.setdefault(event['event_type'],event['timestamp'])
            for name,begin,end in [('prefill_queue_s','issued','context_begin'),
                                   ('prefill_s','context_begin','context_end'),
                                   ('migration_wait_s','context_end','migration_begin'),
                                   ('kv_transfer_s','migration_begin','migration_end'),
                                   ('decode_queue_s','migration_end','decoding_begin')]:
                delta=first[end]-first[begin] if begin in first and end in first else None
                result[name]=delta if delta is not None and delta>=0 else None
            emit(result)
        except Exception as e:
            emit({'request_id':row['request_id'],'status':'error','error':repr(e)})
            raise
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    def reap():
        for t in list(pending):
            if t.done():
                pending.remove(t); t.result()
    try:
        for row in rows:
            delay=start+row['arrival_time_s']-clock()
            if delay>0: await sleep(delay)
            reap()
            if len(pending)>=max_pending:
                raise RuntimeError('Pending limit reached; aborting instead of changing the arrival process')
            pending.add(asyncio.create_task(one(row)))
            await sleep(0)
        while pending:
            await asyncio.wait(pending,return_when=asyncio.FIRST_COMPLETED)
            reap()
    finally:
        for task in pending: task.cancel()
        await asyncio.gather(*pending,return_exceptions=True)
