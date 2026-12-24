"""Build report/report.pdf.   Run:  python report/make_report.py"""

from pdf_tools import *

AUTHOR = "Erik Hayrapetyan"
n = Numbers()

story = [
    p("Transfer learning versus training from scratch on small data", TITLE),
    p(f"{AUTHOR} · Deep Learning, YSU · Topic 2, dataset EuroSAT · December 2026", BYLINE),

    p("1. Question", H1),
    p("At how many labelled examples per class does a pretrained backbone stop being necessary, and when does "
      "fine-tuning overtake a frozen backbone? We answer this for a ResNet-18 pretrained on ImageNet (photos of "
      "objects and animals) and moved to EuroSAT (satellite images of land). The baseline is the same network "
      "trained from random weights on the same images for the same number of steps."),

    p("2. Setup", H1),
    p("<b>Data.</b> EuroSAT (RGB) has 27,000 images of 64 × 64 pixels in 10 classes such as Forest, Highway and "
      "River. It has no official test split, so we made one with a fixed seed: 300 test and 100 validation images per "
      "class. From the remaining images we draw 10, 20, 30, 50, 100, 500 or 1500 labelled training images per class; "
      "which images are drawn depends on the seed of the run. Images are normalized with the ImageNet mean and "
      "standard deviation and randomly flipped left-right and up-down."),
    p("<b>Model.</b> ResNet-18. Its last layer is replaced by a new linear head with 10 outputs. "
      "The backbone has 11,176,512 weights and the head 5,130. We compare three methods:"),
    *bullets([
        "<b>From scratch</b> (baseline): random weights, everything is trained.",
        "<b>Frozen backbone</b>: ImageNet weights, only the new head is trained. The backbone stays in evaluation mode, "
        "so its BatchNorm statistics do not change either.",
        "<b>Fine-tuning</b>: ImageNet weights, everything is trained, the backbone with a smaller learning rate."]),
    p("<b>Training.</b> Identical for all methods: the same number of steps, batch size 64, cross-entropy loss, SGD with momentum 0.9, "
      "weight decay 0.0001 and cosine decay of the learning rate. The weights after the last step are used."),
    p("<b>Choice of learning rates.</b> Only on the validation set, with 100 images per class (seeds 100 and 101) and "
      "1500 images per class (seed 100). The best average gave 0.01 for training from scratch and 0.003 for the frozen "
      f"backbone's head. For fine-tuning the head uses 0.01 and the backbone 0.003. The final results use {n.seeds} other seeds. "
      "The test set was used only for final runs, and no setting was changed after seeing it."),
    p(f"<b>Training length.</b> The main runs ({len(n.results)}) have 2000 steps. We repeated the whole experiment with 500 and with 10,000 steps "
      f"({n.length_runs} runs, seeds 0, 1 and 2, same learning rates). These lengths, the budgets 20 and 30 and two of the five main seeds were added "
      "after the first results, to make the answer more precise. All final runs used a Tesla T4 GPU: on Google Colab, and 41 of the "
      "10,000-step runs on Kaggle."),

    p("3. Results", H1),
    p("Main result: 2000 training steps", H2),
    table(n.main_table(), [3.1] + [1.98] * 7, center_from=1),
    Spacer(1, 4),
    p("<b>Table 1.</b> Test accuracy in percent for each number of labelled images per class, 2000 steps. "
      f"Mean ± standard deviation over {n.seeds} seeds.", CAPTION),
    *bullets([
        f"<b>Pretraining helps at every budget.</b> Fine-tuning leads training from scratch by "
        f"{n.gap('finetune', 'scratch', 10)} points at 10 images per class and still by "
        f"{n.gap('finetune', 'scratch', 1500)} points at 1500.",
        f"<b>Fine-tuning is better than the frozen backbone from 20 images per class on.</b> At 20 it leads by "
        f"{n.gap('finetune', 'frozen', 20)} points and in {n.wins(20)} of {n.seeds} seeds. At 10 there is no clear winner: "
        f"{n.m('finetune', 10)} and {n.m('frozen', 10)} %, and fine-tuning is ahead in only {n.wins(10)} of {n.seeds} seeds.",
        f"<b>Pretraining saves labels.</b> Fine-tuning with 50 images per class ({n.m('finetune', 50)} %) is better than "
        f"training from scratch with 1500 ({n.m('scratch', 1500)} %), which is 30 times more labels."]),

    p("Does the effect of the sample size depend on the training length?", H2),
    picture("results/training_lengths.png", 16.4,
            "<b>Figure 1.</b> Test accuracy against the number of labelled images per class for three training lengths. "
            "Mean and standard deviation over the same 3 seeds in all panels."),
    table(n.lengths_table(), [1.6, 3.3] + [1.7] * 7, center_from=2),
    Spacer(1, 4),
    p("<b>Table 2.</b> The means of Figure 1 in percent. The 2000-step rows use 3 of the 5 seeds of Table 1.", CAPTION),
    *bullets([
        "<b>Fine-tuning is best at all three lengths from 20 images per class on</b>, in every seed. At 10 images it and the frozen "
        "backbone are about equal at every length.",
        f"<b>The order of the other two depends on both data and time.</b> The frozen backbone is ahead of training from scratch everywhere, "
        f"except with 1500 images and 10,000 steps, where scratch reaches {n.st('scratch', 1500, 10000)} % and the frozen backbone "
        f"{n.st('frozen', 1500, 10000)} %. With 500 images it is still behind ({n.st('scratch', 500, 10000)} and {n.st('frozen', 500, 10000)} %).",
        f"<b>More labels help training from scratch only if there is time to use them.</b> From 500 to 1500 images its accuracy "
        f"changes by {n.gain('scratch', 500)} points with 500 steps, by {n.gain('scratch', 2000)} with 2000 and by {n.gain('scratch', 10000)} with 10,000.",
        f"<b>Pretraining also saves time.</b> With 1500 images, the lead of fine-tuning over scratch shrinks from {n.lead(500)} to "
        f"{n.lead(2000)} and {n.lead(10000)} points as training gets longer. But fine-tuning for 500 steps ({n.st('finetune', 1500, 500)} %) is better than "
        f"training from scratch for 10,000 ({n.st('scratch', 1500, 10000)} %)."]),

    picture("results/lr_sweep.png", 14.2,
            "<b>Figure 2.</b> Fine-tuning with different backbone learning rates (head rate fixed at 0.01). Validation "
            "accuracy, mean of 2 seeds. Dashed and dotted lines: the other two methods with their chosen rates.",
            heading="Extra experiment: the backbone learning rate"),
    p(f"With 100 images per class the accuracy is {n.swept(0.0001, 100):.2f} % at rate 0.0001, about the same as the frozen "
      f"backbone ({n.tuned('frozen', 0.003, 100):.2f} %), because the backbone hardly moves. It is best around 0.003 "
      f"({n.swept(0.003, 100):.2f} %). At 1.0 it falls to {n.swept(1.0, 100):.2f} %, close to training from scratch "
      f"({n.tuned('scratch', 0.01, 100):.2f} %). With 1500 images the fall is smaller and starts later."),

    p("4. Discussion", H1),
    p(f"<b>Why training from scratch is weak with few labels.</b> It has about 11 million weights to learn. With 10 images "
      f"per class it fits its training images perfectly ({n.m('scratch', 10, 'train_acc')} %) but gets only "
      f"{n.m('scratch', 10)} % on the test set: this is overfitting. The first layers of an ImageNet network already detect "
      "edges, colours and textures, and these are useful for satellite images too. The pretrained methods do not have "
      "to learn them from a few hundred images."),
    p(f"<b>Why the frozen backbone stops improving.</b> Only 5,130 weights are trained, so it is logistic regression on "
      f"fixed features. With 1500 images per class its training accuracy ({n.m('frozen', 1500, 'train_acc')} %) is about equal "
      f"to its test accuracy ({n.m('frozen', 1500)} %). It no longer overfits; it underfits, also after 10,000 steps, because the features were made "
      "for objects and cannot adapt to land seen from above."),
    p("<b>Why fine-tuning needs some data.</b> It can adapt the features, but needs enough examples to know how. With 10 "
      "images per class there is not enough information, so it does not reliably beat the frozen backbone. From 20 images on it does."),
    p("<b>Why a large backbone rate is harmful.</b> Large steps move the weights far from their pretrained values in the "
      "first updates, when the head is still random and its gradients carry little information. The ImageNet knowledge is "
      "lost, and what remains is similar to training from scratch."),
    p(f"<b>Limited by data or by time.</b> At 10 images per class the network already fits all its training images after 500 steps "
      f"({n.st('scratch', 10, 500, 'train_acc')} %). Further steps only repeat images that it already knows. At 1500 images "
      f"500 steps show each image only about twice, and the training accuracy is {n.st('scratch', 1500, 500, 'train_acc')} %: the network "
      "still underfits, and more steps help. The pretrained methods start close to a good solution and need fewer steps."),
    p("<b>Limitations.</b> (1) The learning rates were tuned for 2000 steps and kept for 500 and 10,000, where other rates may be "
      "better. (2) Images are 64 × 64 pixels, but the backbone was pretrained on 224 × 224, which probably makes the frozen features "
      "weaker. (3) The random split may put neighbouring pieces of the same region into training and test, so all accuracies may be "
      "somewhat optimistic. (4) We used one dataset and one architecture."),

    p("5. Conclusion", H1),
    p(f"On EuroSAT a pretrained backbone did not stop being necessary for the best accuracy at any budget we tested, up to "
      f"1500 labelled images per class: fine-tuning was still {n.gap('finetune', 'scratch', 1500)} points better than training "
      f"from scratch with 2000 steps and {n.lead(10000)} points better with 10,000. A <i>frozen</i> backbone stops being "
      "necessary earlier: with 10,000 steps, training from scratch passes it between 500 and 1500 images per class. This needs both many "
      "labels and long training; with few labels longer training does not help. Fine-tuning overtakes the frozen backbone at 10 to 20 images per "
      "class: at 10 there is no clear winner, from 20 on it always won, provided that the backbone learning rate is not too large."),

    p("Reproduction and sources", H2),
    p("<font name='Mono' size='7.5'>python download_data.py; python run_all.py</font> repeats Table 1; "
      "<font name='Mono' size='7.5'>run_all.py sweep</font> and <font name='Mono' size='7.5'>run_all.py lengths</font> repeat Figure 2 and Table 2. "
      "Data: Helber et al., <i>EuroSAT</i>, IEEE JSTARS 2019. Network: He et al., <i>Deep Residual Learning for Image "
      "Recognition</i>, CVPR 2016, weights from torchvision. Method: course Lecture 9, Transfer Learning. "
      "The code and text were prepared with the help of an AI assistant (Claude).", CAPTION),
]

build("report/report.pdf", "Transfer learning versus training from scratch on small data", AUTHOR, story)
