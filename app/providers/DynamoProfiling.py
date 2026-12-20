"""Continuous DynamoDB verification, independent of sensors and worker transport."""
from __future__ import annotations
import copy
import hashlib
import json
from app.providers.GeneratedDynamoInputs import (
    typed_inventory, verified_audit, validate_fixture, TOKEN, UUID4,
)
from app.providers.ProviderProfileAuditWorker import MAX_IDS, MAX_BYTES


class DynamoProfileOracle:
    """A fixed request sequence; absolute CRUD updates or reviewed append UUID4."""
    def __init__(self,case,*,random=False):
        self.case=case;self.random=random
        self.fixture=validate_fixture(case['dynamodb'])
        self.seed=typed_inventory(self.fixture)
        self.trace=verified_audit(case['dynamo_audit'],self.fixture)
        self.final=case['dynamo_final']
        self.seed_ids=[]
        self.max_ids=0
        if random:
            self.seed_ids=[r['trip_id']['S'] for r in self.seed['hotel_booking']]
            item=self.trace[0]['item']
            # Conservative JSON byte and row bounds; include UUID growth and delimiters.
            each=len(json.dumps(item,ensure_ascii=True).encode())+128
            seed_bytes=len(json.dumps(self.seed,ensure_ascii=True).encode())
            self.max_ids=min(MAX_IDS-sum(map(len,self.seed.values())),(MAX_BYTES-seed_bytes)//each)
            if self.max_ids<2: raise ValueError('DynamoDB UUID profiling fixture exceeds capacity')
        # The admitted operations contain only absolute SET, put, delete and reads.
        # An identical request sequence leaves the same state after its first cycle.
        self.limit=self.max_ids if random else 10_000_000

    def policy(self):
        return {'expected':self.trace,'random':self.random,'seed_ids':self.seed_ids,
                'max_ids':self.max_ids,'request_limit':self.limit*len(self.trace)}

    @staticmethod
    def summary(inventory):
        encoded=json.dumps(inventory,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode()
        return {'tables':len(inventory),'items':sum(map(len,inventory.values())),
                'bytes':len(encoded),'state_sha256':hashlib.sha256(encoded).hexdigest()}

    def expected_inventory(self,ids):
        if not self.random:
            if ids: raise RuntimeError('Unexpected DynamoDB UUID evidence')
            return self.final
        final=copy.deepcopy(self.seed)
        for identifier in ids:
            item=copy.deepcopy(self.trace[0]['item']);item['trip_id']={'S':identifier}
            final['hotel_booking'].append(item)
        final['hotel_booking'].sort(key=lambda row:(row['trip_id']['S'],row['booking_id']['S']))
        return final

    def validate_snapshot(self,counters):
        if (type(counters) is not dict or set(counters)!={'matched','bad','ids'} or counters['bad'] is not False
                or type(counters['matched']) is not int or not 0<=counters['matched']<=self.limit*len(self.trace)
                or counters['matched']%len(self.trace) or type(counters['ids']) is not list):
            raise RuntimeError('DynamoDB continuous ordered audit failed')
        ids=counters['ids']
        if (any(type(i) is not str or not UUID4.fullmatch(i) or i in self.seed_ids for i in ids)
                or ids!=sorted(set(ids))
                or (len(ids)!=counters['matched']//len(self.trace) if self.random else bool(ids))):
            raise RuntimeError('DynamoDB continuous UUID inventory invalid')
        return set(ids)

    def verify_window(self,before,after,invocations,actual):
        previous,current=self.validate_snapshot(before),self.validate_snapshot(after)
        if (type(invocations) is not int or invocations<=0 or not previous<=current
                or after['matched']-before['matched']!=invocations*len(self.trace)
                or (self.random and len(current-previous)!=invocations)):
            raise RuntimeError('DynamoDB operation count differs from completed invocations')
        if actual!=self.expected_inventory(current):
            raise RuntimeError('DynamoDB final table inventory differs from attested effects')
        return {'status':'passed','protocol':'ordered_dynamodb_crud_cycles_v1','invocations':invocations,
                'verified_operations':invocations*len(self.trace),'total_verified_operations':after['matched'],
                'new_uuid_count':len(current-previous),'final_state_sha256':self.summary(actual)['state_sha256']}

    def verify_output(self,value,previous,after):
        from app.validation.PythonReferenceWorker import equivalent_generated_json
        if self.random:
            fresh=set(after['ids'])-set(previous['ids'])
            if (type(value) is not dict
                    or len(fresh)!=1 or value.get('trip_id')!=next(iter(fresh))
                    or not equivalent_generated_json({**value,'trip_id':TOKEN},self.case['expected'])):
                raise RuntimeError('Returned DynamoDB UUID does not identify this invocation insert')
        elif not equivalent_generated_json(value,self.case['expected']):
            raise RuntimeError('DynamoDB repeated output differs from validated case')

