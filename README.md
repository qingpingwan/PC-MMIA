# PC-MMIA 
This is where you'll find the code implementation for our paper"**Tracing Training Footprints: A Calibration Approach for Membership Inference Attacks Against Multimodal Large Language Models**". 📚

## 🔭Brief Introduction
[TO DO]


## 🛠️Dependency
+ python 3.9+
+ torch 2.2.0+
+ transformers 4.41.2+
+ numpy 1.26.4+
+ huggingface-hub 0.22.2+



## 📦Dataset
We need to use the pixmo-cap-qa, NoCaps and flickr30k datasets.

The original datasets can be downloaded from : [pixmo-cap-qa](https://huggingface.co/datasets/allenai/pixmo-cap-qa), [NoCaps](https://huggingface.co/datasets/HuggingFaceM4/NoCaps) and [flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k).

You can download the processed datasets through this [link](https://pan.baidu.com/s/1femsb3ppTBEs-EtWiMdc0w?pwd=wjet).


## 🚀Citation
 ```
@inproceedings{zheng-etal-2025-tracing,
    title = "Tracing Training Footprints: A Calibration Approach for Membership Inference Attacks Against Multimodal Large Language Models",
    author = "Zheng, Xiaofan  and
      Zhang, Huixuan  and
      Wan, Xiaojun",
    editor = "Christodoulopoulos, Christos  and
      Chakraborty, Tanmoy  and
      Rose, Carolyn  and
      Peng, Violet",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2025",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-emnlp.931/",
    pages = "17179--17191",
    ISBN = "979-8-89176-335-7",
    abstract = "With the increasing scale of training data for Multimodal Large Language Models (MLLMs) and the lack of data details, there is growing concern about privacy breaches and data security issues. Under black-box access, exploring effective Membership Inference Attacks (MIA) has garnered increasing attention. In real-world applications, where most samples are non-members, the issue of non-members being over-represented in the data manifold, leading to misclassification as member samples, becomes more prominent. This has motivated recent work to focus on developing effective difficulty calibration strategies, producing promising results. However, these methods only consider text-only input during calibration, and their effectiveness is diminished when migrated to MLLMs due to the presence of visual embeddings. To address the above problem, we propose PC-MMIA, focusing on visual instruction fine-tuning data. PC-MMIA is based on the idea that tokens located in poorly generalized local manifolds can better reflect traces of member samples that have been trained. By employing bidirectional perturbation of image embeddings to capture tokens critical to MIA and assigning them different weights, we achieve difficulty calibration. Experimental results demonstrate that our proposed method surpasses existing methods."
}
 ```



