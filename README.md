

<h1 align="center">
    <img src="./imgs/logo.jpg" alt="Logo" style="height: 3em; display: inline-block; vertical-align: middle;"> <br>UGPhysics
</h1>
<p align="center">
    <a href="https://arxiv.org/abs/2502.00334">
        <img alt="Static Badge" src="https://img.shields.io/badge/Paper-Arxiv-red">
    </a>
    <a href="https://huggingface.co/datasets/UGPhysics/ugphysics">
        <img alt="Static Badge" src="https://img.shields.io/badge/HFDataset-UGPhysics-yellow">
    </a>
</p>

## 🔥News

- *2026-12-14* — We released [UGPhysics v1.1](https://huggingface.co/datasets/UGPhysics/ugphysics/tree/v1.1) with revisions to 344 problems in both English and Chinese. We corrected answer keys, replaced mismatched solutions, added missing context and reconstructed some multiple-choice questions. We removed three problems with insufficient information (IDs 1007, 2771 and 3820), leaving **5,517 problems** with their original IDs. For reproducibility, please report the dataset revision and use the [previous revision](https://huggingface.co/datasets/UGPhysics/ugphysics/tree/523e71bc4e33356bb19de4af38c128796e8a8770) for earlier experiments. Thanks to [MurrayC7 and nickvash-FP](https://github.com/YangLabHKUST/UGPhysics/issues/3), [SpiritsYouthHarmony](https://github.com/YangLabHKUST/UGPhysics/issues/5), [nadeaujonny](https://github.com/YangLabHKUST/UGPhysics/issues/6) and [NotUnHackable](https://huggingface.co/datasets/UGPhysics/ugphysics/discussions/2) for reporting these issues.
- *2025-05-01*: UGPhysics is accepted to ICML 2025.
- *2025-02-01*: We have released the UGPhysics dataset and Our Paper on Arxiv.

------


*UGPhysics is a large-scale and comprehensive benchmark tailored for evaluating the physics problem-solving abilities of LLMs across multiple UnderGraduate-level Physics (UGPhysics) disciplines, comprising 5,517 distinct problems in three main domains, 13 core subjects, and 59 key topics.*

![HeadPicture](./imgs/overview.jpg)

## 🏆 Leaderboard
coming soon!

## 🫵🏻 Test your own model

#### Download Data
```bash
git clone https://huggingface.co/datasets/UGPhysics/ugphysics
mv ugphysics/* ./data/
```

#### Export Your Key
```bash
export OPENAI_BASE_URL=your_base_url
export OPENAI_API_KEY=your_key
```

#### Inference

For closed-source LLMs, please replace `${MODEL}` and `${SUBJECT}` by the LLM and subject you want to test.
```bash
python codes/infer_close.py --model ${MODEL} --subject ${SUBJECT}
```

For open-source LLMs, we will use `vllm` to accelerate inference.

```bash
python codes/generate_open.py --model ${MODEL} --system ${SYS_PROMPT} --subject ${SUBJECT} --tensor_parallel_size 8
```
where `SYS_PROMPT` is the system prompt, e.g., "Please reason step by step, and put your final answer within \\boxed{}.".



#### Evaluate
Remember to export your keys as mentioned above. 
```bash
python codes/eval.py --model_path ${MODEL} --subject ${SUBJECT} 
```

## 💬 Citation
Thanks for the open source code of [OlympiadBench](https://github.com/OpenBMB/OlympiadBench) and [OlympicArena](https://github.com/GAIR-NLP/OlympicArena).
Our `README.md` is adapted from [OmniMath](https://github.com/KbsdJames/Omni-MATH).

If you find our work interesting and meaningful, welcome to give a 🌟 to our repo and cite our paper.
```
@article{xu2025ugphysics,
  title={UGPhysics: A Comprehensive Benchmark for Undergraduate Physics Reasoning with Large Language Models},
  author={Xu, Xin and Xu, Qiyun and Xiao, Tong and Chen, Tianhao and Yan, Yuchen and Zhang, Jiaxin and Diao, Shizhe and Yang, Can and Wang, Yang},
  journal={arXiv preprint arXiv:2502.00334},
  year={2025}
}
```
