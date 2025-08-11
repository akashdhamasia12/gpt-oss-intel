from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import intel_extension_for_pytorch as ipex
from unittest.mock import patch

# [Ignore] [SLOW] Download local model 
# huggingface-cli download openai/gpt-oss-120b --include "original/*" --local-dir gpt-oss-20b/
model_dir = "/home/sdp/gptoss/gpt-oss-20b/original/"

model_id = "openai/gpt-oss-20b"

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

############ [SLOW] #########################

# model = AutoModelForCausalLM.from_pretrained(
#     model_dir,
#     torch_dtype=torch.bfloat16,
# )                         
#########################################

########### [Faster using CPU] [Used from https://jira.devtools.intel.com/browse/IDCWE-568]

# fake cuda (return tensor as is)
def _noop_cuda_tensor(self, *args, **kwargs):
    return self

print("[load] model -> CPU (bf16)")
with (
    patch("torch.cuda.is_available", lambda: True),
    patch("torch.cuda.get_device_capability", lambda device=None: (8, 0)),
    patch.object(torch.Tensor, "cuda", _noop_cuda_tensor),
):
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cpu",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

############################################################

model.eval()
model.to("xpu")
model = ipex.llm.optimize(model.eval(), dtype="bfloat16", device="xpu", inplace=True)

prompt = "Explain gravity in simple terms."

inputs = tokenizer(prompt, return_tensors="pt").to("xpu")

# Generate output
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
    )

output = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("Generated Output:\n", output)