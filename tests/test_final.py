"""Regression checks for configurable feature extraction and checkpoint selection."""
import tempfile
import hashlib
import json
import unittest
from pathlib import Path
import numpy as np
from modules.experiment import vectorizer, selection_key
from modules.features import save_sparse, load_sparse
from modules.data import Corpus
from verify_submission import verify_sources


class FinalPipelineTests(unittest.TestCase):
    def test_colab_source_check_without_notebook_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'notebooks').mkdir()
            content='print("restored source")\n'
            (root/'main.py').write_text(content,encoding='utf-8')
            manifest={'main.py':hashlib.sha256(content.encode()).hexdigest()}
            (root/'notebooks/runtime_source_manifest.json').write_text(json.dumps(manifest))
            verify_sources(root)
            (root/'main.py').write_text('print("changed source")\n',encoding='utf-8')
            with self.assertRaises(AssertionError):
                verify_sources(root)

    def test_checkpoint_fingerprint_tracks_training_but_not_test_labels(self):
        corpus=Corpus('toy',{'fit':['a'],'val':['b'],'test':['c']},
                      {'fit':np.array([0]),'val':np.array([1]),'test':np.array([0])},['zero','one'],8)
        before=corpus.training_fingerprint()
        corpus.y['test'][0]=1
        self.assertEqual(before,corpus.training_fingerprint())
        corpus.text['val'][0]='different validation text'
        self.assertNotEqual(before,corpus.training_fingerprint())

    def test_hybrid_vocabulary_uses_fit_only(self):
        cfg=dict(representation='word_char',tokenizer='regex',stop_words=False,max_ngram=2,char_max=5)
        vec=vectorizer(cfg)
        fit=vec.fit_transform(['activate my card','activate my card','card arrived late','card arrived late'])
        vocabulary=dict(vec.transformer_list)['word'].vocabulary_
        vec.transform(['unseen validation secret'])
        self.assertNotIn('validation',vocabulary)
        self.assertEqual(fit.shape[0],4)

    def test_saved_hybrid_preserves_values_and_shape(self):
        cfg=dict(representation='word_char',tokenizer='regex',stop_words=False,max_ngram=2,char_max=5)
        vec=vectorizer(cfg)
        x=vec.fit_transform(['transfer pending','transfer pending','lost card','lost card'])
        matrices={s:x for s in ('fit','val','test')}
        y={s:np.array([0,0,1,1]) for s in matrices}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'hybrid.h5'
            save_sparse(path,matrices,y)
            restored=load_sparse(path)
        for s in matrices:
            self.assertEqual(restored[s].shape,x.shape)
            self.assertEqual((restored[s]!=x).nnz,0)

    def test_accuracy_priority_and_f1_tie_break(self):
        candidates=[dict(accuracy=.90,f1_macro=.91),dict(accuracy=.91,f1_macro=.89),dict(accuracy=.91,f1_macro=.90)]
        self.assertEqual(max(candidates,key=selection_key),candidates[2])

if __name__=='__main__':
    unittest.main()
