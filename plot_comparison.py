import matplotlib.pyplot as plt
epochs = [1, 2, 3, 4, 5]
baseline_train_acc = [0.4874, 0.6218, 0.6667, 0.7027, 0.7241]
attention_train_acc = [0.5117, 0.6471, 0.6993, 0.7310, 0.7561]
plt.figure(figsize=(8, 5))
plt.plot(epochs, baseline_train_acc, marker='o', linestyle='-', color='b', linewidth=2, label='Baseline CNN (Train Acc)')
plt.plot(epochs, attention_train_acc, marker='s', linestyle='-', color='r', linewidth=2, label='CNN + SE-Block (Train Acc)')
plt.xlabel('Epochs (前5轮)', fontsize=12)
plt.ylabel('Training Accuracy', fontsize=12)
plt.title('Model Convergence Comparison (First 5 Epochs)', fontsize=14)
plt.xticks(epochs)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('attention_comparison.png', dpi=300)
print("对比图已生成：attention_comparison.png")