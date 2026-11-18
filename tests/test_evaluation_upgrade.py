import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from evaluation.overlap import shingles,OverlapIndex,token_chunks,BASE,MASK
from evaluation.final import clean_windows, score


class EvaluationUpgradeTest(unittest.TestCase):
    def test_screening_excludes_input_and_final_target(self):
        rows=[dict(offset=i,count=4,nll_sum=8) for i in (0,4,8)]
        # Position four is both the first window's last target and next input.
        docs=[dict(start=4,stop=5,exclude_from_screened_subset=True)]
        self.assertEqual(clean_windows(rows,docs,13),rows[2:])
        self.assertEqual(score(rows)['ce'],2.)
        self.assertIsNone(score([])['ce'])

    def test_split_metadata_describes_the_intersection(self):
        from pretraining.prepare import SPLIT_METADATA
        counts=dict(validation=0,train=0,excluded=0)
        for a in range(100):
            for b in range(100):
                key='validation' if a<2 and b<2 else 'train' if a>=2 and b>=2 else 'excluded'
                counts[key]+=1
        self.assertEqual({k:v/10000 for k,v in counts.items()},
            SPLIT_METADATA['expected_input_document_fractions_under_independent_hashes'])

    def test_rolling_hash_is_position_independent(self):
        a=np.arange(70,dtype='<u2')*7
        expected=[sum((int(a[i+j])+1)*pow(BASE,j,1<<64) for j in range(13))&MASK for i in range(58)]
        self.assertEqual(shingles(a).tolist(),expected)
        self.assertEqual(shingles(a)[20:30].tolist(),shingles(a[20:42]).tolist())

    def test_exact_near_unrelated_and_repeated_spans(self):
        eos=65000;rng=np.random.default_rng(12)
        a=rng.integers(0,10000,200,dtype='<u2');b=rng.integers(0,10000,200,dtype='<u2')
        c=rng.integers(0,10000,200,dtype='<u2')
        val=np.concatenate([a,[eos],b,[eos],c,[eos]]).astype('<u2')
        index=OverlapIndex(val,eos)
        modified=b.copy();modified[90]=12000
        repetitive=np.tile(c[:20],20)
        train=np.concatenate([a,[eos],modified,[eos],repetitive,[eos]]).astype('<u2')
        index.scan(train,0,'training_pool');results=index.results['training_pool']
        self.assertEqual(results[0]['exact_matches'],1)
        self.assertTrue(results[1]['confirmed_overlap'])
        self.assertGreater(results[1]['verified_containment'],.8)
        self.assertFalse(results[2]['confirmed_overlap'])
        self.assertEqual(results[2]['best_shared'],8)

    def test_shared_validation_shingles_reach_each_document(self):
        eos=65000;a=np.arange(160,dtype='<u2')
        b=a.copy();b[-10:]=1000
        val=np.concatenate([a,[eos],b,[eos]]).astype('<u2')
        index=OverlapIndex(val,eos);index.scan(np.append(a,np.uint16(eos)),0,'train')
        self.assertTrue(index.results['train'][0]['confirmed_overlap'])
        self.assertTrue(index.results['train'][1]['confirmed_overlap'])

    def test_shard_boundaries_and_eos_never_create_false_shingles(self):
        eos=65000;data=np.array(list(range(90))+[eos]+list(range(100,205)),dtype='<u2')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);shards=[]
            for i,part in enumerate([data[:50],data[50:120],data[120:]]):
                p=root/f'{i}.bin';p.write_bytes(part.tobytes())
                shards.append(dict(path=p.name,tokens=len(part),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            m=dict(document_separator=eos,splits={'train':shards})
            chunks=list(token_chunks(m,root,'train',target=31))
            np.testing.assert_array_equal(np.concatenate(chunks),data)
            self.assertEqual([len(x) for x in chunks],[91,105])
        # A sequence spanning two documents must not match a validation document.
        target=np.arange(100,dtype='<u2')
        index=OverlapIndex(np.append(target,np.uint16(eos)),eos,minimum=1,threshold=.01)
        split=np.concatenate([target[:6],[eos],target[6:12],[eos]]).astype('<u2')
        index.scan(split,0,'train')
        self.assertEqual(index.results['train'][0]['best_shared'],0)


if __name__=='__main__':unittest.main()
