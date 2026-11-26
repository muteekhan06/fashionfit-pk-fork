"""Local authoring check; notebook files are not required inside the runtime code ZIP."""
import ast
import hashlib
import json
import unittest
from pathlib import Path

class NotebookPackage(unittest.TestCase):
    def test_eight_syntax_valid_unexecuted_notebooks_bound_to_code(self):
        folder=Path(__file__).resolve().parents[1]/'deliverables'
        notebooks=list((folder/'08_NOTEBOOKS').glob('*.ipynb'));self.assertEqual(len(notebooks),8)
        digest=hashlib.sha256((folder/'07_CODE/FashionFit_Advisor_V4_Code.zip').read_bytes()).hexdigest()
        for p in notebooks:
            nb=json.loads(p.read_text(encoding='utf-8')); all_code=''
            for c in nb['cells']:
                if c['cell_type']=='code':
                    source=''.join(c['source']);ast.parse(source,filename=p.name);all_code+=source
                    self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'],[])
            self.assertIn(digest,all_code)

if __name__=='__main__':unittest.main()
