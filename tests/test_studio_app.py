import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock,patch
from fastapi.testclient import TestClient
from pydantic import ValidationError
from scripts import app_server
from studio import coach as coaching

class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=TestClient(app_server.app)
        cls.shot=app_server.lookup('sid_1_01')

    def test_catalog_and_endpoints(self):
        rows=self.c.get('/api/shots').json()
        archive=[r for r in rows if not r['live'] and r['has_trackman']]
        self.assertEqual(len(archive),72)
        for r in archive:
            for key in ['carry','best_prediction','total_actual','best_total_yd','best_carry_side_ft','best_total_side_ft']:
                if key.startswith('best_') and not r['used_primary_model']:
                    self.assertIsNone(r[key])
                    self.assertTrue(r['fallback_reason'])
                else:
                    self.assertIsInstance(r[key],(float,int))
        self.assertEqual(self.c.get('/api/shots/nope').status_code,404)
        self.assertEqual(self.c.get('/api/video/sid_1_01',headers={'Range':'bytes=0-15'}).status_code,206)
        self.assertEqual(self.c.get('/.env').status_code,404)

    def test_film_cache_marks_and_timing(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(coaching,'CACHE',Path(tmp)):
            rows=app_server.archive().values()
            for row in rows:
                frames=[p['frame'] for p in coaching.packet(row)['phases']]
                self.assertEqual(len(set(frames)),6)
                self.assertEqual(sorted(frames),frames)
                self.assertIn(frames[4]-frames[3],(2,3))
                self.assertEqual(coaching.packet(row)['marks']['face_cue'] is not None,True)
                film=coaching.film_review(row)
                self.assertEqual(len(film['report']['practice']),3)
                self.assertTrue(film['report']['links'])
                for card in film['report']['phases']:
                    self.assertTrue(card['tools'])
                    for topic in card['tools']:
                        self.assertNotIn('rehearsal',topic)
                        self.assertNotRegex(topic['feedback']+' '+topic['metric_callout'],
                                            r'(?i)\b(drill|rehearse|practice|rewatch|film three|toggle between)\b')
                self.assertEqual(coaching.film_review(row),film)
                self.assertIsNotNone(coaching.packet(row)['marks']['guide'])
        pilot=coaching.packet(app_server.lookup('rohan_1_04'))
        self.assertEqual(pilot['phases'][4]['frame'],74)
        self.assertIn('reviewed',pilot['impact_source'])

    def test_benchmarks_matched(self):
        records=self.c.get('/api/benchmarks').json()
        self.assertEqual(len(records),11)
        for target in records:
            for study in {m['source'] for m in target['runs']}:
                m=next(x for x in target['runs'] if x['source']==study)
                self.assertGreater(m['baseline'],0)
                self.assertEqual(m['n'],sum(s['used_primary_model'] for s in self.c.get('/api/shots').json() if not s['live'] and s['has_trackman']))
                self.assertGreater(m['n'],1)

    def test_phases_and_offline_schema(self):
        p=coaching.packet({**self.shot,'club_available':False})
        self.assertNotIn('club_rotation_proxy_deg',p)
        times=[x['seconds'] for x in p['phases']]
        self.assertEqual(sorted(set(times)),times)
        result=coaching.offline(p).model_dump()
        self.assertEqual(len(result['phases']),6)
        with self.assertRaises(ValidationError):
            coaching.Coaching.model_validate({**result,'drills':[]})
        self.assertEqual(result,coaching.offline(p).model_dump())

    def test_gemini_cache_and_rate_limit(self):
        p=coaching.packet(self.shot)
        response=coaching.offline(p).model_dump_json()
        with tempfile.TemporaryDirectory() as tmp,patch.object(coaching,'CACHE',Path(tmp)),patch.dict(os.environ,GEMINI_API_KEY='unit-test'),patch('google.genai.Client') as factory,patch('studio.coach.subprocess.run') as encode:
            encode.return_value.stdout=b'test video'
            generate=factory.return_value.__enter__.return_value.models.generate_content
            generate.side_effect=RuntimeError('rate limit')
            video=Path('fixture.mp4')
            self.assertEqual(coaching.coach(self.shot,video)['source'],'Local telemetry coach')
            generate.side_effect=None;generate.return_value.text=response
            self.assertEqual(coaching.coach(self.shot,video)['source'],'Gemini')
            parts=generate.call_args.kwargs['contents']
            self.assertEqual(parts[0].inline_data.mime_type,'video/mp4')
            self.assertIn('head_impact',parts[1])
            self.assertNotIn('hip_tilt_deg',parts[1])
            self.assertIn('predicted_carry_yd',parts[1])
            self.assertEqual(coaching.coach(self.shot,video,False)['source'],'Gemini · cached')
            self.assertEqual(generate.call_count,2)

    def test_reject_invalid_upload_and_cross_origin(self):
        self.assertEqual(self.c.post('/api/uploads',files={'video':('x.txt',b'invalid')}).status_code,422)
        self.assertEqual(self.c.post('/api/coach/sid_1_01?online=true',headers={'Origin':'http://example.org'}).status_code,403)

if __name__=='__main__':unittest.main()
