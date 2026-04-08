from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer, QuantoConfig
from dotenv import load_dotenv
import torch
import gc
import os

load_dotenv()
HF_TOKEN=os.getenv("HF_TOKEN")
login(HF_TOKEN, add_to_git_credential=True)

# instruct models and 1 reasoning model
LLAMA = "meta-llama/Llama-3.2-1B-Instruct"
PHI = "microsoft/Phi-4-mini-instruct"
GEMMA = "google/gemma-3-270m-it"
QWEN = "Qwen/Qwen3-4B-Instruct-2507"
DEEPSEEK = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

messages = [
    {"role": "user", "content": "Tell a joke for a room of Data Scientists"}
]

# Quantization config — using optimum-quanto (Mac/MPS-compatible replacement for bitsandbytes)
# NOTE: This appears to silently fail on a Mac M3 Max (i.e. everything runs WITOUT quantization)
quant_config = QuantoConfig(weights="int8")

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(LLAMA)
tokenizer.pad_token = tokenizer.eos_token
inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", return_dict=False).to("mps")

print("Raw Token Inputs:", inputs)

# The model
model = AutoModelForCausalLM.from_pretrained(LLAMA, quantization_config=quant_config).to("mps")

# how much memory does the model take up?
memory = model.get_memory_footprint() / 1e6
print(f"Memory footprint: {memory:,.1f} MB")

"""## Looking under the hood at the Transformer model

The next cell prints the HuggingFace `model` object for Llama.

This model object is a Neural Network, implemented with the Python framework PyTorch. The Neural Network uses the architecture invented by Google scientists in 2017: the Transformer architecture.

Now take a look at the layers of the Neural Network that get printed in the next cell. Look out for this:

- It consists of layers
- There's something called "embedding" - this takes tokens and turns them into 4,096 dimensional vectors. We'll learn more about this in Week 5.
- There are then 16 sets of groups of layers (32 for Llama 3.1) called "Decoder layers". Each Decoder layer contains three types of layer: (a) self-attention layers (b) multi-layer perceptron (MLP) layers (c) batch norm layers.
- There is an LM Head layer at the end; this produces the output
"""

print(model)

outputs = model.generate(inputs, max_new_tokens=80)
print(outputs[0])

# Well that doesn't make much sense!
# How about this..

print(tokenizer.decode(outputs[0]))

"""## A couple of quick notes on the next block of code:

I'm using a HuggingFace utility called TextStreamer so that results stream back.
To stream results, we simply replace:  
`outputs = model.generate(inputs, max_new_tokens=80)`  
With:  
`streamer = TextStreamer(tokenizer)`  
`outputs = model.generate(inputs, max_new_tokens=80, streamer=streamer)`

Also I've added the argument `add_generation_prompt=True` to my call to create the Chat template. This ensures that Phi generates a response to the question, instead of just predicting how the user prompt continues. Try experimenting with setting this to False to see what happens. You can read about this argument here:

https://huggingface.co/docs/transformers/main/en/chat_templating#what-are-generation-prompts
"""

# Wrapping everything in a function - and adding Streaming and generation prompts

def generate(model, messages, quant=True, max_new_tokens=80):
    print(f"Generating with {model}...")
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.pad_token = tokenizer.eos_token
    input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True, return_dict=False).to("mps")
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device="mps")
    streamer = TextStreamer(tokenizer)
    if quant:
        model = AutoModelForCausalLM.from_pretrained(model, quantization_config=quant_config).to("mps")
    else:
        model = AutoModelForCausalLM.from_pretrained(model).to("mps")
    outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens, streamer=streamer)

messages = [
    {"role": "user", "content": "Tell a joke about an aspiring LLM engineer and a security researcher"}
]

# Uncomment any of these generate callsto try with other models

# generate(LLAMA, messages)
# generate(PHI, messages)
# generate(GEMMA, messages, quant=False)
# generate(QWEN, messages)
# generate(DEEPSEEK, messages, quant=False, max_new_tokens=500)