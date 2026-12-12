import { Disclaimer } from "../components/ui";

const Sec = ({ title, children }) => (<section className="card"><h2 className="text-lg">{title}</h2><div className="mt-3 space-y-3 text-slate-300">{children}</div></section>);

export function About() {
  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div><h1 className="text-2xl">About ForensiX AI</h1><p className="muted mt-1">An explainable deep-learning system for image forgery detection and localization.</p></div>
      <Sec title="What it does"><p>ForensiX AI classifies an uploaded image as authentic or forged, predicts whether the manipulation looks like splicing or copy-move, outlines the suspected region and shows a Grad-CAM view of where the model focused.</p></Sec>
      <Sec title="What it does not do">
        <p><strong className="text-white">Object removal</strong> is not predicted. The public datasets used here do not provide reliable object-removal labels, and a category that was never trained would only produce made-up answers.</p>
        <p><strong className="text-white">It is not proof.</strong> Outputs are probabilities from a statistical model. They can be wrong, particularly on image sources unlike the training data, and should not be used as legal evidence.</p>
        <p><strong className="text-white">AI-generated image detection</strong> is a separate problem and is not part of this detector.</p>
      </Sec>
      <Sec title="Your data"><p>Uploaded images are stored privately under your account, are never served publicly, and can be deleted from the history page, which also removes related reports.</p></Sec>
      <Disclaimer />
    </div>
  );
}

export function Methodology() {
  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div><h1 className="text-2xl">Research and methodology</h1></div>
      <Sec title="Dual-branch architecture">
        <p><strong className="text-white">RGB branch.</strong> ResNet-50 (ImageNet initialization, used up to stage 3 for a stride-16 feature map) extracts visual and texture features.</p>
        <p><strong className="text-white">Noise branch.</strong> The noise residual is computed as the image minus its 3×3 median-filtered version. A custom CNN that keeps full resolution in its first layer learns inconsistencies in that residual.</p>
        <p><strong className="text-white">Fusion.</strong> Feature maps are concatenated, projected with a 1×1 convolution and passed through a transformer-style self-attention block so each position can be compared with every other position.</p>
        <p><strong className="text-white">Heads.</strong> A classifier predicts authentic, splicing or copy-move. A four-stage upsampling decoder predicts a pixel mask. Training combines weighted cross-entropy with binary cross-entropy and Dice loss; the mask loss is skipped for forged images that have no ground-truth mask.</p>
      </Sec>
      <Sec title="Datasets and leakage">
        <p>Supported: CASIA v2.0, Columbia Uncompressed and NIST 2016 (via manifest). Images that share source photos, or are byte-identical, are grouped before splitting, and the splitter asserts that no group appears in more than one split.</p>
      </Sec>
      <Sec title="Evaluation protocol">
        <p>Metrics on the held-out test split: accuracy, precision, recall, F1, ROC-AUC, IoU, Dice, inference time, confusion matrix and ROC curve. An ablation compares RGB-only, noise-only, RGB + noise and RGB + noise + self-attention under an identical protocol. Robustness is measured under JPEG compression, resizing and Gaussian blur.</p>
      </Sec>
      <Sec title="Explainability">
        <p>Grad-CAM is computed on the fused feature map for the forged-versus-authentic log-odds. It reveals which regions influenced the decision. It does not demonstrate that those regions were tampered with.</p>
      </Sec>
      <Sec title="Known limitations">
        <p>Heavy re-compression, resizing and screenshots weaken noise traces. Datasets such as CASIA contain acquisition biases that a model can exploit; performance on them may not transfer to other cameras or editing tools. Resizing the input to a fixed square discards some fine noise detail.</p>
      </Sec>
      <Disclaimer />
    </div>
  );
}
