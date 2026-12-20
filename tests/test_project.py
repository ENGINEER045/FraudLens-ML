import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import app
from data_tools import generate, FIELDS, BENCHMARK, validate
from train import split, train, threshold_for, evaluate


class Pipeline(unittest.TestCase):
    def test_deterministic(self):
        pd.testing.assert_frame_equal(generate(200),generate(200))

    def test_validation(self):
        for field,value in [('hour',24),('new_device',2),('distance_km',-1),('amount',np.inf),('transactions_1h',.5)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate(generate(5)[FIELDS].assign(**{field:value}),FIELDS)

    def test_ordered_split(self):
        a,b,c=split(generate(5000))
        self.assertEqual([len(a),len(b),len(c)],[3000,1000,1000])
        self.assertTrue(a.index.max()<b.index.min()<b.index.max()<c.index.min())

    def test_threshold(self):
        y=[0,0,1,1]
        scores=np.array([.02,.15,.2,.32])
        threshold,f2=threshold_for(y,scores)
        self.assertAlmostEqual(threshold,.2)
        self.assertAlmostEqual(f2,1)
        report=evaluate(y,scores,threshold)
        self.assertEqual((report['tp'],report['fp'],report['fn']),(2,0,0))

    def test_anonymized_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            frame=pd.DataFrame(np.random.default_rng(42).random((600,30)),columns=BENCHMARK)
            frame['Class']=(frame.V5>.9).astype(int)
            frame.to_csv(path/'benchmark.csv',index=False)
            model,report=train(path/'benchmark.csv',path)
            self.assertEqual(report['fields'],BENCHMARK)
            self.assertEqual(model.n_features_in_,30)


class Dashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            generate(4000).to_csv(path/'labeled.csv',index=False)
            train(path/'labeled.csv',path)
            app.model,app.report=joblib.load(path/'model.joblib')
        cls.client=app.app.test_client()
        cls.url='http://127.0.0.1'
        cls.data=generate(4)[FIELDS]
        cls.headers={'X-FraudLens':'local'}

    def test_home(self):
        self.assertEqual(self.client.get(self.url+'/').status_code,200)
        r=self.client.get(self.url+'/metrics.json').get_json()
        self.assertEqual(r['winner']['ap'],max(m['ap'] for m in r['models']))
        self.assertTrue(any(x['cut']==r['winner']['threshold'] for x in r['tradeoffs']))

    def test_single_batch_match(self):
        single=self.client.post(self.url+'/score',headers=self.headers,json=self.data.iloc[0].to_dict()).get_json()
        batch=self.client.post(self.url+'/score',headers=self.headers,data=self.data.to_csv(index=False)).get_json()
        self.assertEqual(len(batch['rows']),4)
        self.assertAlmostEqual(single['score'],batch['rows'][0]['score'])
        self.assertEqual(single['review'],single['score']>=app.report['winner']['threshold'])

    def test_bad_request(self):
        self.assertEqual(self.client.post(self.url+'/score',json={}).status_code,403)
        for raw in [b'',b'wrong,columns\n1,2',generate(1).to_csv(index=False)]:
            self.assertEqual(self.client.post(self.url+'/score',headers=self.headers,data=raw).status_code,400)
