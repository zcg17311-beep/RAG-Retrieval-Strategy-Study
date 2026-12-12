import unittest
from unittest.mock import patch,Mock
import numpy as np
from experiment import plan,complete,payload
from retrieve import ranks,bm25
from metrics import score

class Tests(unittest.TestCase):
    def test_scoring(self):
        self.assertEqual(score("Ａ B。",["ab","苹果"]),(1,1))
        self.assertEqual(score("哈哈",["哈"]),(0,2/3))
        self.assertEqual(score("。",[""]),(0,0))
        self.assertEqual(score("147",[147.0]),(1,1))

    def test_order(self):
        s = bm25(["北京大学","上海","上海"],["上海"])
        self.assertEqual(ranks(s).tolist(),[[3,1,2]])

    def test_design(self):
        jobs,rows = plan()
        main = [r for r in rows if r["sample"]]
        self.assertEqual(len(main),1600)
        self.assertEqual(len(set(r["gold"] for r in main)),200)
        self.assertEqual(len({r["qid"] for r in rows if r["disagree"]}),311)
        for r in rows:
            self.assertIn(r["uid"],jobs)
            if r["group"]=="oracle":
                self.assertEqual(r["docs"],[r["gold"]])
            elif r["group"]=="closed":
                self.assertEqual(r["docs"],[])
            else:
                self.assertEqual(len(set(r["docs"])),int(r["group"][-1]))

    @patch("experiment.requests.post")
    def test_api(self,post):
        body = payload("谁？",["小明。"])
        post.return_value=Mock(status_code=401)
        with self.assertRaisesRegex(RuntimeError,"401"):
            complete(body,"mock")
        post.return_value=Mock(status_code=200)
        post.return_value.json.return_value=dict(model="mock",usage={},created=0,
            choices=[dict(finish_reason="stop",message=dict(content="小明"))])
        self.assertEqual(complete(body,"mock")["prediction"],"小明")
        self.assertNotIn("mock",str(body))

if __name__=="__main__":
    unittest.main()
