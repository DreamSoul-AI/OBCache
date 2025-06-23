"""
An example of LLM generation using the kv-cache utilities.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
from utils_lm.cache_utils import *
from utils_lm.generation_utils import LMGenerator, LMGenerationConfig
from utils import replace_attn_fwd, seed_everything

from utils_lm.cache_utils import OBCache
from utils_lm.utils import OBCScoreTracker

from transformers.cache_utils import Cache, DynamicCache


ckpt_pth = "../../../../Models/Qwen2-0.5B-Instruct" # ckpt_pth = "/Desktop/Qwen2-0.5B-Instruct" local ckpt path
model = AutoModelForCausalLM.from_pretrained(ckpt_pth)
tokenizer = AutoTokenizer.from_pretrained(ckpt_pth)
# replace_attn_fwd(model, "qwen2")
print("model and tokenizer loaded")

# prompt = "Give me a short introduction to large language model."
prompt = "###\nArticle: Prison Link Cymru had 1,099 referrals in 2015-16 and said some ex-offenders were living rough for up to a year before finding suitable accommodation. Workers at the charity claim investment in housing would be cheaper than jailing homeless repeat offenders. The Welsh Government said more people than ever were getting help to address housing problems. Changes to the Housing Act in Wales, introduced in 2015, removed the right for prison leavers to be given priority for accommodation. Prison Link Cymru, which helps people find accommodation after their release, said things were generally good for women because issues such as children or domestic violence were now considered. However, the same could not be said for men, the charity said, because issues which often affect them, such as post traumatic stress disorder or drug dependency, were often viewed as less of a priority. Andrew Stevens, who works in Welsh prisons trying to secure housing for prison leavers, said the need for accommodation was \"chronic\". \"There's a desperate need for it, finding suitable accommodation for those leaving prison there is just a lack of it everywhere,\" he said. \"It could take six months to a year, without a lot of help they could be on the streets for six months. \"When you think of the consequences of either being on the street, especially with the cold weather at the moment or you may have a roof over your head, sometimes there is only one choice.\" Mr Stevens believes building more one-bedroom flats could help ease the problem. \"The average price is a hundred pounds a week to keep someone in a rented flat, prison is a lot more than that so I would imagine it would save the public purse quite a few pounds,\" he said. Official figures show 830 one-bedroom properties were built in the year to March 2016, of an overall total of 6,900 new properties in Wales. Marc, 50, who has been in and out of prison for the past 20 years for burglary offences, said he struggled to find accommodation each time he was released. He said he would ask himself: \"Where am I going to stay? Where am I going to live? Have I got somewhere where I can see my daughter.\" \"You're put out among the same sort of people doing the same sort of thing, and it's difficult, it's difficult to get away from it. It's like every man for himself, there's nothing.\" Marc has now found stable accommodation with homeless charity Emmaus and said it had been life changing. \"You feel safe, you got hot food, you've got company of people in similar situations to yourself but all dealing with different issues. It's a constructive, helpful atmosphere,\" he said. Tom Clarke, chief executive of Emmaus South Wales, agreed there was not enough support available. \"We do still see [people] homeless on the streets, so clearly they haven't got accommodation and haven't got provision,\" he said. \"I think the key is connecting people with the services they need. I don't delude myself that Emmaus can offer a one size fits all for everyone, we can't. \"But there must be other opportunities and given suitable encouragement I believe that can and should happen.\" A Welsh Government spokesman said the national pathway for homeless services to children, young people and adults in the secure estate had prevented many people from losing their home whilst serving their prison sentence. It added there were already significant demands for one-bedroom flats across the public and private sector and it was providing 20,000 new affordable homes in the next five years.\n\nSummarize the above article in 1 sentence.\n"
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) # Required template for Qwen2
seed_everything(42)

# lm_generator = LMGenerator(model, tokenizer)
# gen_config = LMGenerationConfig(max_gen_length=128, min_gen_length=64, # length parameters
#                                 do_sample=True, temperature=0.7, top_k=20, top_p=0.8) # default qwen2 generation configs

# past_key_values = DynamicCache() # specify cache type
# past_key_values = SinkCache(model, window_length=64, num_sink_tokens=4)
# past_key_values = CaMCache(model, m=32, evict_method='h2o', window_length=64, num_heavy_tokens=4)
past_key_values = OBCache(model, 
                          score_tracker=OBCScoreTracker(p=1, use_act=True),
                        #   window_length=64, num_heavy_tokens=4,
                          window_ratio=0.5, heavy_ratio=0.1,
                          )
# past_key_values = H2OCache(model, 
#                            score_tracker=OBCScoreTracker(p=1, use_hist_attn=True, use_act=False, accumulative=True),
#                            window_length=64, num_heavy_tokens=4) #window_ratio=0.5, heavy_ratio=0.1)
# print(isinstance(past_key_values, Cache))
# outputs = lm_generator.generate(text, gen_config, past_key_values)
# print("generated response: \n", outputs.generated_text)

outputs = model.generate(
    input_ids=tokenizer.encode(text, return_tensors="pt").to(model.device), 
    past_key_values=past_key_values,
    return_dict_in_generate=True,
    output_attentions=True,
    max_new_tokens=128, 
    min_new_tokens=70, 
    do_sample=True, 
    temperature=0.7, 
    top_k=20, 
    top_p=0.8
)

generated_text = tokenizer.decode(
                outputs.sequences[0].tolist(),
                skip_special_tokens=True,
            ).strip()
print("generated response: \n", generated_text)


# from transformers import Qwen2Model, LlamaModel

