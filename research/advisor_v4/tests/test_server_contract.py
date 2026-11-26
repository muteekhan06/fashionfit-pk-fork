"""HTTP boundary tests with mocked GPU availability; never neural inference."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

class WorkerBoundary(unittest.TestCase):
    def test_worker_requires_auth_and_rejects_bad_upload_without_loading_models(self):
        from fastapi.testclient import TestClient
        from fashionfit_v4.server import serve
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{'FF_SERVER_TOKEN':'test-only-not-a-real-key'}),patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.get_device_name',return_value='MOCK_GPU_FOR_HTTP_TEST_ONLY'),patch('uvicorn.run') as start:
            serve(Path(td),'baseline');app=start.call_args.args[0]
            with TestClient(app) as client:
                self.assertTrue(client.get('/health').json()['auth_required'])
                files={'image':('bad.png',b'not an image','image/png')}
                self.assertEqual(client.post('/segment',files=files).status_code,401)
                response=client.post('/segment',files=files,headers={'Authorization':'Bearer test-only-not-a-real-key'})
                self.assertEqual(response.status_code,400)
                self.assertEqual(client.post('/segment',files=files,headers={'Authorization':'Bearer wrong'}).status_code,401)

if __name__=='__main__':unittest.main()
