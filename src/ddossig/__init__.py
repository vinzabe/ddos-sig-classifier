"""ddossig — volumetric attack classification that reports honest metrics.

Two traps define this problem, and most write-ups fall into both:

  * **Accuracy is meaningless here.** Attack traffic is a fraction of a percent of
    windows, so a classifier that predicts "never an attack" scores 99.9% accurate.
    This library refuses to report accuracy as a headline and leads with
    precision/recall/PR-AUC instead.
  * **A flash crowd looks like an attack.** A product launch produces a traffic
    spike from many sources. Distinguishing it from a DDoS is the actual skill, and
    a classifier trained only on volume cannot do it.

It also watches for concept drift, because "normal" traffic in month six is not the
normal the model was fitted on.
"""
__version__ = "1.0.0"
