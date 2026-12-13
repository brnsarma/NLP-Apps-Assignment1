import matplotlib.pyplot as plt

# Your actual metric results
k_values = list(range(1, 11))
recall_scores = [0.7200, 0.8200, 0.8800, 0.8800, 0.8800, 0.8800, 0.8800, 0.8800, 0.8800, 0.8800]

plt.figure(figsize=(8, 5))
plt.plot(k_values, recall_scores, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)

plt.title('Extractive QA: Recall@K', fontsize=14, fontweight='bold')
plt.xlabel('K (Number of Top Candidates)', fontsize=12)
plt.ylabel('Recall@K', fontsize=12)
plt.xticks(k_values)
plt.ylim(0.6, 1.0) # Set limits to focus on the relevant range
plt.grid(True, linestyle='--', alpha=0.7)

# Save the plot
plt.savefig('deliverables/recall_at_k_plot.png', dpi=300, bbox_inches='tight')
plt.show()
print("Plot saved as 'recall_at_k_plot.png'")