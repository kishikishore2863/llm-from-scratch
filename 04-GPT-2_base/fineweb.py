# import os
# import multiprocessing as  mp
# import numpy as np
# import tiktoken
# from datasets import load_dataset
# from tqdm import tqdm


# local_dir = 'edu_fineweb10B'
# remote_name = 'sample-10BT'
# shard_size = int(1e8) #100M tokens per shard, total of 100 shards

# #create the cahe the local directory if it does not exist
# DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__),local_dir)
# os.makedirs(DATA_CACHE_DIR, exist_ok=True)

# #download the dataset
# fw = load_dataset('HuggingFaceFW/fineweb-edu',name=remote_name, split='train')

# #init the tokenizer
# enc = tiktoken.get_encoding('gpt2')
# eot = enc._special_tokens['<|endoftext|>']
# def tokenize(doc):
#     #tokenizes a single document and returns a numpy array of uint16 tokens 
#     tokens = [eot]
#     tokens.extend(enc.encode_ordinary(doc['text']))
#     tokens_np = np.array(tokens)
#     assert (0 <= tokens_np).all() and (tokens_np <2**16).all(), "tokens must be in the range of uint16"
#     tokens_np_uint16 = tokens_np.astype(np.uint16)
#     return tokens_np_uint16


# def write_datafile(filename, tokens):
#     #write the tokens to a binary file
#     with open(filename, 'wb') as f:
#         f.write(tokens.tobytes())   




# #tokenize all documetn and write output shards, each of shard_size tokens (last shard may be smaller)
# nprocs = max(1, os.cpu_count()//2)
# with mp.Pool(nprocs) as pool:
#     shard_index =0
#     #preallocate buffer to hold current shard
#     all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
#     token_count =0
#     progress_bar = None
#     for tokens in pool.imap(tokenize, fw, chunksize=16):
#         #is there enough space in the current sahrd for the new tokens?
#         if token_count + len(tokens) < shard_size:
#             #simply append token to current shard
#             all_tokens_np[token_count:token_count+len(tokens)] = tokens
#             token_count += len(tokens)
#             #upate progress bar
#             if progress_bar is None:
#                 progress_bar = tqdm(total = shard_size, unit='tokens', desc=f'shard {shard_index}')
#             progress_bar.update(len(tokens))
#         else:
#             #write the current shard to disk
#             split = 'val' if shard_index == 0 else 'train'
#             filename= os.path.join(DATA_CACHE_DIR,f"edufineweb-{split}-{shard_index:06d}")
#             #split the document into whatever fits in this shard; the remainder goes to 
#             remainder = shard_size - token_count
#             all_tokens_np[token_count:token_count+remainder] = tokens[:remainder]
#             write_datafile(filename, all_tokens_np)
#             shard_index += 1
#             progress_bar = None
#             #populate the next shard with the leftovers of the current doc
#             all_tokens_np[:len(tokens)-remainder] = tokens[remainder:]
#             token_count = len(tokens)-remainder

#     #write any remaining tokens to a last shard
#     if token_count != 0:
#         split = 'val' if shard_index == 0 else 'train'
#         filename= os.path.join(DATA_CACHE_DIR,f"edufineweb-{split}-{shard_index:06d}")
#         write_datafile(filename, all_tokens_np[:token_count])


















import os
import multiprocessing as  mp
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


local_dir = 'edu_fineweb10B'
remote_name = 'sample-10BT'
shard_size = int(1e8) #100M tokens per shard, total of 100 shards

#create the cahe the local directory if it does not exist
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__),local_dir)
os.makedirs(DATA_CACHE_DIR, exist_ok=True)

#init the tokenizer
enc = tiktoken.get_encoding('gpt2')
eot = enc._special_tokens['<|endoftext|>']
def tokenize(doc):
    #tokenizes a single document and returns a numpy array of uint16 tokens 
    tokens = [eot]
    tokens.extend(enc.encode_ordinary(doc['text']))
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np <2**16).all(), "tokens must be in the range of uint16"
    tokens_np_uint16 = tokens_np.astype(np.uint16)
    return tokens_np_uint16


def write_datafile(filename, tokens):
    #write the tokens to a binary file
    with open(filename, 'wb') as f:
        f.write(tokens.tobytes())   


if __name__ == '__main__':
    #download the dataset
    fw = load_dataset('HuggingFaceFW/fineweb-edu',name=remote_name, split='train')

    #tokenize all documetn and write output shards, each of shard_size tokens (last shard may be smaller)
    nprocs = max(1, os.cpu_count()//2)
    with mp.Pool(nprocs) as pool:
        shard_index =0
        #preallocate buffer to hold current shard
        all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
        token_count =0
        progress_bar = None
        for tokens in pool.imap(tokenize, fw, chunksize=16):
            #is there enough space in the current sahrd for the new tokens?
            if token_count + len(tokens) < shard_size:
                #simply append token to current shard
                all_tokens_np[token_count:token_count+len(tokens)] = tokens
                token_count += len(tokens)
                #upate progress bar
                if progress_bar is None:
                    progress_bar = tqdm(total = shard_size, unit='tokens', desc=f'shard {shard_index}')
                progress_bar.update(len(tokens))
            else:
                #write the current shard to disk
                split = 'val' if shard_index == 0 else 'train'
                filename= os.path.join(DATA_CACHE_DIR,f"edufineweb-{split}-{shard_index:06d}.bin")
                #split the document into whatever fits in this shard; the remainder goes to 
                remainder = shard_size - token_count
                if progress_bar is None:
                    progress_bar = tqdm(total = shard_size, unit='tokens', desc=f'shard {shard_index}')
                progress_bar.update(remainder)
                all_tokens_np[token_count:token_count+remainder] = tokens[:remainder]
                write_datafile(filename, all_tokens_np)
                progress_bar.close()
                shard_index += 1
                progress_bar = None
                #populate the next shard with the leftovers of the current doc
                all_tokens_np[:len(tokens)-remainder] = tokens[remainder:]
                token_count = len(tokens)-remainder

        #write any remaining tokens to a last shard
        if token_count != 0:
            split = 'val' if shard_index == 0 else 'train'
            filename= os.path.join(DATA_CACHE_DIR,f"edufineweb-{split}-{shard_index:06d}.bin")
            write_datafile(filename, all_tokens_np[:token_count])