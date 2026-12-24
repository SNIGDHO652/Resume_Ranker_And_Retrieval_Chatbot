from unittest import TestCase
from unittest.mock import patch
from io import BytesIO
import numpy as np
import fitz
import app,train
from streamlit.testing.v1 import AppTest

class Encoder:
    def encode(self,rows,**kwargs):
        return np.array([[float("Python" in r),float("CUDA" in r),.01] for r in rows])

class Regression(TestCase):
    def test_chunk_boundary(self):
        for size,n in [(0,0),(5,5),(1,2),(2,-1)]:
            with self.assertRaises(ValueError):
                app.token_chunk_text('a b c d e f',size,n)
        self.assertEqual(app.token_chunk_text('a b c d e',3,1),['a b c','c d e'])
        self.assertEqual(app.token_chunk_text('  ',3,1),[])
    def test_pdf_memory(self):
        with fitz.open() as doc:
            doc.new_page().insert_text((50,50),'sample')
            data=BytesIO(doc.tobytes())
        self.assertIn('sample',app.extract_text_from_pdf(data))
        with self.assertRaises(ValueError):
            app.extract_text_from_pdf(BytesIO(b'bad'))
    def test_new_upload(self):
        s=dict(rag_index=1,semantic_scored=2,analyses=3,built_with=4,timings={})
        with self.assertRaises(ValueError):app.replace_uploads(s,'',[('a','x')])
        self.assertIn('rag_index',s)
        app.replace_uploads(s,'New',[('new','sample')])
        self.assertEqual(set(s),{'jd_text','resumes'})
    @patch.object(app,'model',Encoder())
    def test_same_name_same_filename(self):
        idx=app.build_rag_index([('a','Sam\nPython'),('a','Sam\nCUDA')],5,0,1)
        self.assertEqual(len(app.candidate_options(idx)),2)
        self.assertIn('CUDA',app.retrieve_topk('Python',idx,1,'1')[0]['chunk_text'])
        self.assertFalse(app.retrieve_topk('Python',idx,1,'Sam'))
    @patch.object(app,'model',Encoder())
    def test_rank(self):
        self.assertEqual(app.score_resumes_against_jd('Python',[('a','CUDA'),('b','Python')])[0]['filename'],'b')
    def test_streamlit_navigation(self):
        at=AppTest.from_file(app.__file__,default_timeout=30).run()
        for name in ["Upload","Ranking","Chatbot","ATS Insights"]:
            self.assertEqual(len(at.radio),1)
            at.radio[0].set_value(name).run()
            self.assertFalse(at.exception)
    def test_train(self):
        weights=train.fit([train.load("training/train.json")])
        self.assertAlmostEqual(sum(weights),1)
        self.assertTrue(all(weights>0))
