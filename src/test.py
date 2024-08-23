from transformers import AutoModelForCausalLM, AutoTokenizer

from models import OPTForCausalLMVQ
from scripts.utils import load_kvvq

cache_dir = "../../"
model_name = "facebook/opt-350m"

vq_path = "../opt_kvvq_ema/step_10000_vq_checkpoint.pth"

prompt1 = ("Adult H. gammarus live on the continental shelf at depths of 0 – 150 metres ( 0 – 492 ft ), " 
           "although not normally deeper than 50 m ( 160 ft ) . They prefer hard substrates , ")
        #    "such as rocks or hard mud , and live in holes or crevices , emerging at night to feed .")

prompt2 = ("Following the outbreak of World War II , No. 1 Squadron was engaged in convoy escort and maritime reconnaissance duties off south @-@ eastern Australia . " 
           "Headlam continued to serve with the squadron as a flight commander until 15 January 1940 , "
           "when he was assigned to Headquarters Laverton as the station navigation officer . "
           "On 27 March he was posted to the staff of RAAF Headquarters , Melbourne ."
           "He was promoted to squadron leader on 1 June 1940 .")
        #    "Two weeks later he married Katherine Bridge at St Paul 's Anglican Church in Frankston ; the couple would have a son and a daughter .")

def predict(model, tokenizer, prompt):
    model_inputs = tokenizer([prompt], return_tensors="pt")
    generated_ids = model.generate(**model_inputs, max_new_tokens=30, do_sample=True)
    response = tokenizer.batch_decode(generated_ids)[0]
    return response

if __name__ == "__main__":
    vq_config = {
            'k_bits': 4, 'v_bits': 4,
            'use_l2norm': True, 'codeword_dim': 1024,
            'use_ema': True, 'ema_decay': .99, 'ema_eps': 1e-5
        }
    model = OPTForCausalLMVQ.from_pretrained(model_name, vq_config, cache_dir=cache_dir, vq_path=vq_path)
    full_model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    print("Loaded KV-VQ LLM")
    print("---Start Testing---")

    response_full = predict(full_model, tokenizer, prompt1)
    response = predict(model, tokenizer, prompt1)
    print(f"------Full-Presicion Response------\n{response_full}")
    print(f"----------VQ-LLM Response----------\n{response}")

    print()

    response_full = predict(full_model, tokenizer, prompt2)
    response = predict(model, tokenizer, prompt2)
    print(f"------Full-Presicion Response------\n{response_full}")
    print(f"----------VQ-LLM Response----------\n{response}")