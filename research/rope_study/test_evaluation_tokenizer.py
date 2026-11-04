import json,pickle,tempfile,unittest
from pathlib import Path
from corpus_sampler import digest
from evaluation_tokenizer import load_locked_tokenizer,ROOT

class TokenizerLockTests(unittest.TestCase):
 def test_original_load_and_changed_artifact_or_corpus_rejected(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);(root/'corpus_v1/expanded').mkdir(parents=True)
   (root/'tokenizer.py').write_bytes((ROOT/'tokenizer.py').read_bytes())
   artifact=root/'corpus_v1/tokenizer_merges.pkl';artifact.write_bytes(pickle.dumps([]))
   manifest=root/'corpus_v1/expanded/manifest.json';manifest.write_text(json.dumps({'tokenizer_sha256':digest(artifact)}))
   protocol={'corpus_manifest_sha256':digest(manifest)}
   merges,meta=load_locked_tokenizer([protocol],root);self.assertEqual(merges,[]);self.assertEqual(meta['tokenizer_sha256'],digest(artifact))
   artifact.write_bytes(pickle.dumps([(b'a',b'b')]))
   with self.assertRaises(RuntimeError):load_locked_tokenizer([protocol],root)
   with self.assertRaises(RuntimeError):load_locked_tokenizer([{'corpus_manifest_sha256':'changed'}],root)
   (root/'tokenizer.py').write_text('# changed implementation')
   with self.assertRaisesRegex(RuntimeError,'implementation'):load_locked_tokenizer([protocol],root)

if __name__=='__main__':unittest.main()
