---
title: "Machine Learning Project: Perceptron"
date:
  created: 2018-01-28
  updated: 2026-12-10
authors:
  - sudhir
pinned: false
tags:
  - Machine Learning
  - Data Science
description: "Introduction to the perceptron, a foundational neural network model."
---

# Perceptron

The perceptron is a fundamental linear classification algorithm and the
building block of neural networks.

<!-- more -->

## Linearly separable data

The algorithm works when classes can be separated by a straight line or
hyperplane.

![Linearly separable data](../../images/perceptron/linsep.jpg)

## Mathematical representation

The perceptron computes a weighted sum and predicts a class using a threshold:

$$
z = \mathbf{w} \cdot \mathbf{x} + b,\qquad
\hat{y} =
\begin{cases}
1 & \text{if } z \ge 0,\\
0 & \text{if } z < 0.
\end{cases}
$$
