# Later-Qwen GGUF header validation (range-fetch, GH Actions)

## qwen4-shard1 — ggml-org/Qwen4-35B-A3B-GGUF@3491e7cd
- file `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` size 10948032 fetched 10948032 B (header_end 10948001)
- arch `qwen4exp` name `Qwen4-35B-A3B` gguf v3 tensors 0 types {}
- tensor bytes 0 elems 0

  - `general.architecture` = 'qwen4exp'
  - `general.file_type` = 15
  - `general.license` = 'apache-2.0'
  - `general.name` = 'Qwen4-35B-A3B'
  - `general.quantization_version` = 2
  - `general.sampling.temp` = 1.0
  - `general.sampling.top_k` = 20
  - `general.sampling.top_p` = 0.949999988079071
  - `general.size_label` = '256x23B'
  - `general.tags` = ['image-text-to-text']
  - `general.type` = 'model'
  - `qwen4exp.attention.compress_ratios` = '<array len=40 first=[0, 0, 0]>'
  - `qwen4exp.attention.head_count` = 16
  - `qwen4exp.attention.head_count_kv` = 2
  - `qwen4exp.attention.indexer.head_count` = 4
  - `qwen4exp.attention.indexer.key_length` = 128
  - `qwen4exp.attention.indexer.top_k` = 2048
  - `qwen4exp.attention.key_length` = 256
  - `qwen4exp.attention.layer_norm_rms_epsilon` = 9.999999974752427e-07
  - `qwen4exp.attention.recurrent_layers` = '<array len=40 first=[1, 1, 1]>'
  - `qwen4exp.attention.value_length` = 256
  - `qwen4exp.block_count` = 40
  - `qwen4exp.context_length` = 1048576
  - `qwen4exp.embedding_length` = 2048
  - `qwen4exp.embedding_length_per_layer_input` = 128
  - `qwen4exp.expert_count` = 256
  - `qwen4exp.expert_feed_forward_length` = 512
  - `qwen4exp.expert_shared_feed_forward_length` = 512
  - `qwen4exp.expert_used_count` = 8
  - `qwen4exp.full_attention_interval` = 4
  - `qwen4exp.hyper_connection.count` = 4
  - `qwen4exp.hyper_connection.low_rank` = 256
  - `qwen4exp.ple.conv_kernel` = 4
  - `qwen4exp.ple.eos_token_id` = 248044
  - `qwen4exp.ple.head_offsets` = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
  - `qwen4exp.ple.head_vocab_sizes` = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
  - `qwen4exp.ple.heads_per_ngram` = 8
  - `qwen4exp.ple.image_token_id` = 248056
  - `qwen4exp.ple.layer_multipliers` = [23703573157769, 20109073645365, 8052911324071]
  - `qwen4exp.ple.layers` = [1]
  - `qwen4exp.ple.ngram_size` = 3
  - `qwen4exp.rope.dimension_count` = 64
  - `qwen4exp.rope.dimension_sections` = [11, 11, 10, 0]
  - `qwen4exp.rope.freq_base` = 10000000.0
  - `qwen4exp.ssm.conv_kernel` = 4
  - `qwen4exp.ssm.group_count` = 16
  - `qwen4exp.ssm.inner_size` = 4096
  - `qwen4exp.ssm.state_size` = 128
  - `qwen4exp.ssm.time_step_rank` = 32
  - `split.count` = 3
  - `split.no` = 0
  - `split.tensors.count` = 882

## qwen4-shard2 — ggml-org/Qwen4-35B-A3B-GGUF@3491e7cd
- file `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` size 27989660224 fetched 67108864 B (header_end 8753)
- arch `None` name `None` gguf v3 tensors 118 types {'F32': 4, 'Q4_K': 109, 'IQ4_NL': 1, 'Q8_0': 3, 'BF16': 1}
- tensor bytes 27989651456 elems 49746788352

  - `split.count` = 3
  - `split.no` = 1
  - `split.tensors.count` = 882

## qwen4-shard3 — ggml-org/Qwen4-35B-A3B-GGUF@3491e7cd
- file `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` size 4897230240 fetched 67108864 B (header_end 48022)
- arch `None` name `None` gguf v3 tensors 764 types {'Q4_K': 11, 'F32': 320, 'BF16': 132, 'Q8_0': 301}
- tensor bytes 4897182208 elems 5771277440

  - `split.count` = 3
  - `split.no` = 2
  - `split.tensors.count` = 882

## qwen38-27b — unsloth/Qwen3.8-27B-GGUF@4af51b35
- file `Qwen3.8-27B-UD-Q4_K_M.gguf` size 16564259744 fetched 67108864 B (header_end 10996621)
- arch `qwen35` name `Qwen3.8-27B` gguf v3 tensors 866 types {'Q6_K': 28, 'F32': 360, 'Q4_K': 74, 'Q5_K': 142, 'IQ4_XS': 142, 'Q3_K': 2, 'Q8_0': 107, 'IQ4_NL': 9, 'IQ3_S': 2}
- tensor bytes 16553263104 elems 27320697856

  - `general.architecture` = 'qwen35'
  - `general.base_model.0.name` = 'Qwen3.8 27B'
  - `general.base_model.0.organization` = 'Qwen'
  - `general.base_model.0.repo_url` = 'https://huggingface.co/Qwen/Qwen3.8-27B'
  - `general.base_model.count` = 1
  - `general.basename` = 'Qwen3.8-27B'
  - `general.description` = 'Renewal of the beloved Qwen model, delivering unmatched intelligence density.'
  - `general.file_type` = 15
  - `general.license` = 'apache-2.0'
  - `general.name` = 'Qwen3.8-27B'
  - `general.quantization_version` = 2
  - `general.quantized_by` = 'Unsloth'
  - `general.repo_url` = 'https://huggingface.co/unsloth'
  - `general.sampling.temp` = 1.0
  - `general.sampling.top_k` = 20
  - `general.sampling.top_p` = 0.949999988079071
  - `general.size_label` = '27B'
  - `general.tags` = ['unsloth']
  - `general.type` = 'model'
  - `quantize.imatrix.chunks_count` = 1251
  - `quantize.imatrix.entries_count` = 497
  - `quantize.imatrix.file` = 'Qwen3.8-27B-GGUF/imatrix_unsloth.gguf'
  - `qwen35.attention.head_count` = 24
  - `qwen35.attention.head_count_kv` = 4
  - `qwen35.attention.key_length` = 256
  - `qwen35.attention.layer_norm_rms_epsilon` = 9.999999974752427e-07
  - `qwen35.attention.value_length` = 256
  - `qwen35.block_count` = 65
  - `qwen35.context_length` = 262144
  - `qwen35.embedding_length` = 5120
  - `qwen35.feed_forward_length` = 17408
  - `qwen35.full_attention_interval` = 4
  - `qwen35.nextn_predict_layers` = 1
  - `qwen35.rope.dimension_count` = 64
  - `qwen35.rope.dimension_sections` = [11, 11, 10, 0]
  - `qwen35.rope.freq_base` = 10000000.0
  - `qwen35.ssm.conv_kernel` = 4
  - `qwen35.ssm.group_count` = 16
  - `qwen35.ssm.inner_size` = 6144
  - `qwen35.ssm.state_size` = 128
  - `qwen35.ssm.time_step_rank` = 48

