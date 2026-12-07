import unittest
import torch
from stat198.trace_response import RecordingAddition,metrics,token_rows

class TraceTests(unittest.TestCase):
    def test_target_row_last_token_and_output_captured_without_modifying_input(self):
        class Block(torch.nn.Module):
            def forward(self,x):return (x*2,)
        block=Block();x=torch.arange(24,dtype=torch.float32).reshape(2,3,4);old=x.clone();v=torch.tensor([1.,2.,3.,4.])
        with RecordingAddition(block,v,row=1) as r:out=block(x)[0]
        self.assertTrue(torch.equal(x,old));self.assertTrue(torch.equal(out,(x+v)*2))
        self.assertTrue(torch.equal(r.before[0],x[1,-1]));self.assertTrue(torch.equal(r.after[0],(x+v)[1,-1]));self.assertTrue(torch.equal(r.output[0],out[1,-1]))
        self.assertTrue(torch.equal(block(x)[0],x*2))
    def test_all_positions_and_projection_cosine(self):
        block=torch.nn.Identity();x=torch.tensor([[[3.,4.],[0.,2.]]])
        with RecordingAddition(block,None,all_positions=True) as r:block(x)
        self.assertTrue(torch.equal(r.before[0],x[0]));self.assertTrue(torch.equal(r.after[0],x[0]))
        m=metrics(r.before[0],torch.tensor([1.,0.]));self.assertEqual(m['projection'],[3.,0.]);self.assertAlmostEqual(m['cosine'][0],.6)
    def test_next_token_offsets_are_one_based_and_eos_kept(self):
        class Tokenizer:
            def decode(self,ids,skip_special_tokens=True):return ''.join({1:'house',2:'\n\n',3:'I',4:' will',5:''}[i] for i in ids)
            def convert_ids_to_tokens(self,token):return str(token)
        rows,text=token_rows(Tokenizer(),[1,2,3,4,5]);self.assertEqual(rows[2]['step'],3);self.assertEqual(rows[2]['character_start'],7);self.assertEqual(rows[2]['text_piece'],'I');self.assertEqual(rows[-1]['character_start'],rows[-1]['character_end']);self.assertEqual(text,'house\n\nI will')
