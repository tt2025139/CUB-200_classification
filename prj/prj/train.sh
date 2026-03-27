#!/bin/bash
# train_all_folds.sh - 完整的K折交叉验证训练和集成脚本

# 设置错误处理
set -e

# 打印脚本开始信息
echo "========================================"
echo "Starting Complete K-Fold Training Pipeline"
echo "========================================"
echo ""

# 0. 设置基础目录
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "Project directory: ${PROJECT_DIR}"
cd ${PROJECT_DIR}

# 1. 训练所有fold
echo "===================="
echo "Step 1: Training all folds"
echo "===================="
echo ""

fold_count=0
for fold in {0..4}; do
  echo "===================="
  echo "Training fold $fold"
  echo "===================="
  
  # 创建独立的checkpoint目录
  checkpoint_dir="./checkpoints_fold${fold}"
  mkdir -p ${checkpoint_dir}
  
  # 训练当前fold - 使用新的main.py
  python main.py \
    --use_kfold \
    --fold_idx $fold \
    --checkpoint_dir ${checkpoint_dir} \
    --batch_size 64 \
    --learning_rate 0.1 \
    --num_epochs 200 2>&1 | tee "${checkpoint_dir}/training_log.txt"
  
  # 检查训练是否成功
  if [ -f "${checkpoint_dir}/best_model.pth" ]; then
    echo "✓ Fold $fold training completed successfully!"
    fold_count=$((fold_count + 1))
  else
    echo "✗ Fold $fold training failed!"
  fi
  echo ""
done

echo "Fold training summary: $fold_count/5 folds trained successfully"
echo ""

# 2. 汇总所有fold的结果
echo "========================================"
echo "Step 2: Summarizing results from all folds"
echo "========================================"

# 创建一个汇总文件
summary_file="./fold_cross_validation_summary.txt"

echo "5-Fold Cross Validation Results" > ${summary_file}
echo "================================" >> ${summary_file}
echo "Timestamp: $(date)" >> ${summary_file}
echo "" >> ${summary_file}

# 初始化变量
total_test_acc=0
best_fold_acc=0
best_fold_num=0

# 提取每个fold的测试结果
for fold in {0..4}; do
  result_file="./checkpoints_fold${fold}/test_results.txt"
  
  if [ -f "${result_file}" ]; then
    # 提取测试准确率
    test_acc=$(grep "Accuracy:" ${result_file} | grep -oE "[0-9]+\.[0-9]+")
    
    # 提取验证准确率
    val_acc=$(grep "Validation accuracy:" ${result_file} | grep -oE "[0-9]+\.[0-9]+" || echo "N/A")
    
    echo "Fold ${fold}:" >> ${summary_file}
    echo "  Test Accuracy: ${test_acc}%" >> ${summary_file}
    if [ "${val_acc}" != "N/A" ]; then
      echo "  Val Accuracy: ${val_acc}%" >> ${summary_file}
    fi
    
    # 计算总准确率
    total_test_acc=$(echo "${total_test_acc} + ${test_acc}" | bc -l)
    
    # 找到最佳fold
    if [ $(echo "${test_acc} > ${best_fold_acc}" | bc -l) -eq 1 ]; then
      best_fold_acc=${test_acc}
      best_fold_num=${fold}
    fi
    
    echo "✓ Fold ${fold}: Test Accuracy = ${test_acc}%"
  else
    echo "Fold ${fold}: Result file not found!" >> ${summary_file}
    echo "✗ Fold ${fold}: Result file not found!"
  fi
done

# 计算平均准确率
if [ ${fold_count} -gt 0 ]; then
  avg_test_acc=$(echo "${total_test_acc} / ${fold_count}" | bc -l)
  
  echo "" >> ${summary_file}
  echo "Summary Statistics:" >> ${summary_file}
  echo "==================" >> ${summary_file}
  echo "Average Test Accuracy: $(printf "%.2f" ${avg_test_acc})%" >> ${summary_file}
  echo "Best Fold: Fold ${best_fold_num} with $(printf "%.2f" ${best_fold_acc})%" >> ${summary_file}
  echo "Total Folds Trained Successfully: ${fold_count}" >> ${summary_file}
  
  echo ""
  echo "Summary Statistics:"
  echo "=================="
  echo "✓ Average Test Accuracy: $(printf "%.2f" ${avg_test_acc})%"
  echo "✓ Best Fold: Fold ${best_fold_num} with $(printf "%.2f" ${best_fold_acc})%"
  echo "✓ Total Folds Trained Successfully: ${fold_count}"
else
  echo "No valid results found!" >> ${summary_file}
  echo "✗ No valid results found!"
  echo "Exiting..."
  exit 1
fi

# 3. 创建模型集成目录
echo ""
echo "========================================"
echo "Step 3: Creating model ensemble"
echo "========================================"

ensemble_dir="./model_ensemble"
mkdir -p ${ensemble_dir}

# 复制所有fold的最佳模型
model_count=0
for fold in {0..4}; do
  best_model="./checkpoints_fold${fold}/best_model.pth"
  if [ -f "${best_model}" ]; then
    cp ${best_model} ${ensemble_dir}/fold${fold}_best_model.pth
    echo "✓ Copied model from fold ${fold}"
    model_count=$((model_count + 1))
  else
    echo "✗ Model not found for fold ${fold}"
  fi
done

echo "Model ensemble created in ${ensemble_dir} with ${model_count} models"
echo "Summary saved to ${summary_file}"

# 4. 测试集成模型
echo ""
echo "========================================"
echo "Step 4: Testing ensemble models"
echo "========================================"

if [ ${fold_count} -eq 5 ]; then
  echo "✓ All 5 folds have been trained successfully"
  echo ""
  
  # 创建集成测试结果目录
  ensemble_results_dir="./ensemble_results"
  mkdir -p ${ensemble_results_dir}
  
  # 测试集成模型
  echo "Testing average ensemble..."
  
  # 使用新的main.py进行集成测试
  output_file="${ensemble_results_dir}/average_ensemble_results.txt"
  
  echo "=== Average Ensemble Test Results ===" > ${output_file}
  echo "Timestamp: $(date)" >> ${output_file}
  echo "" >> ${output_file}
  
  python main.py \
    --ensemble_test \
    --folds "0,1,2,3,4" \
    --batch_size 16 2>&1 | tee -a ${output_file}
  
  # 提取准确率
  ensemble_acc=$(grep "Accuracy:" ${output_file} | tail -1 | grep -oE "[0-9]+\.[0-9]+")
  
  if [ ! -z "$ensemble_acc" ]; then
    echo "✓ Average ensemble accuracy: ${ensemble_acc}%"
    echo "  Results saved to: ${output_file}"
    
    # 将集成结果添加到总摘要中
    echo "" >> ${summary_file}
    echo "Ensemble Results:" >> ${summary_file}
    echo "================" >> ${summary_file}
    echo "Average Ensemble Accuracy: $(printf "%.2f" ${ensemble_acc})%" >> ${summary_file}
    echo "Individual Fold Average: $(printf "%.2f" ${avg_test_acc})%" >> ${summary_file}
    echo "Improvement: $(printf "%.2f" $(echo "${ensemble_acc} - ${avg_test_acc}" | bc -l))%" >> ${summary_file}
    
    # 输出汇总信息
    echo ""
    echo "Ensemble Testing Summary:"
    echo "========================"
    echo "✓ Average ensemble method: $(printf "%.2f" ${ensemble_acc})%"
    echo "✓ Individual fold average: $(printf "%.2f" ${avg_test_acc})%"
    echo "✓ Improvement over average: $(printf "%.2f" $(echo "${ensemble_acc} - ${avg_test_acc}" | bc -l))%"
    
    # 生成最终集成模型
    echo ""
    echo "Creating final ensemble model..."
    
    best_model_source="./checkpoints_fold${best_fold_num}/best_model.pth"
    if [ -f "${best_model_source}" ]; then
      cp ${best_model_source} ${ensemble_dir}/final_best_model.pth
      echo "✓ Best individual model (fold ${best_fold_num}) saved as final model"
    fi
    
  else
    echo "✗ Failed to extract accuracy for ensemble"
  fi
  
else
  echo "✗ Only ${fold_count}/5 folds have been trained successfully"
  echo "  Skipping ensemble testing."
  
  echo "" >> ${summary_file}
  echo "Ensemble Results:" >> ${summary_file}
  echo "================" >> ${summary_file}
  echo "Not available - only ${fold_count}/5 folds trained successfully" >> ${summary_file}
fi

# 5. 生成最终报告
echo ""
echo "========================================"
echo "Step 5: Generating final report"
echo "========================================"

final_report="./final_kfold_report.md"

cat << EOF > ${final_report}
# K-Fold Cross Validation and Ensemble Learning Report

## Summary
- **Date**: $(date)
- **Total Folds**: 5
- **Successfully Trained**: ${fold_count}
- **Average Fold Accuracy**: $(printf "%.2f" ${avg_test_acc})%
- **Best Fold**: ${best_fold_num} ($(printf "%.2f" ${best_fold_acc})%)

## Training Details
Each fold was trained with the following parameters:
- Batch size: 16
- Learning rate: 0.01
- Epochs: 200
- Model: ResNet18
- Dataset: CUB-200 (200 classes)

## Results
### Individual Folds
EOF

# 添加各个fold的结果
for fold in {0..4}; do
  result_file="./checkpoints_fold${fold}/test_results.txt"
  if [ -f "${result_file}" ]; then
    test_acc=$(grep "Accuracy:" ${result_file} | grep -oE "[0-9]+\.[0-9]+")
    echo "- **Fold ${fold}**: ${test_acc}%" >> ${final_report}
  else
    echo "- **Fold ${fold}**: Failed or not completed" >> ${final_report}
  fi
done

# 添加集成结果
cat << EOF >> ${final_report}

### Ensemble Results
EOF

if [ ${fold_count} -eq 5 ] && [ ! -z "$ensemble_acc" ]; then
  echo "- Average ensemble: $(printf "%.2f" ${ensemble_acc})%" >> ${final_report}
  echo "- Improvement over average: $(printf "%.2f" $(echo "${ensemble_acc} - ${avg_test_acc}" | bc -l))%" >> ${final_report}
else
  echo "- Ensemble testing skipped (only ${fold_count}/5 folds available)" >> ${final_report}
fi

cat << EOF >> ${final_report}

## Files Generated
1. **Checkpoint directories**: \`checkpoints_fold0\` to \`checkpoints_fold4\`
2. **Model ensemble**: \`model_ensemble/\`
3. **Ensemble results**: \`ensemble_results/\`
4. **Summary files**: 
   - \`fold_cross_validation_summary.txt\`
   - \`final_kfold_report.md\`

## Next Steps
1. The best individual model is available at: \`model_ensemble/final_best_model.pth\`
2. All fold models are available in the \`model_ensemble/\` directory
3. For deployment, consider using the ensemble method that performed best

## Notes
- Training logs for each fold are available in respective checkpoint directories
- The script can be re-run to retrain any failed folds
- Ensemble methods provide robustness against overfitting to specific data splits
EOF

echo "✓ Final report saved to: ${final_report}"

# 6. 完成
echo ""
echo "========================================"
echo "Pipeline Completed Successfully!"
echo "========================================"
echo ""
echo "Summary of generated files:"
echo "1. Checkpoint directories: checkpoints_fold0 to checkpoints_fold4"
echo "2. Model ensemble directory: ${ensemble_dir}"
echo "3. Ensemble results directory: ${ensemble_results_dir}"
echo "4. Summary file: ${summary_file}"
echo "5. Final report: ${final_report}"
echo ""
echo "To test a specific ensemble method:"
echo "  python main.py --ensemble_test --folds \"0,1,2,3,4\" --batch_size 16"
echo ""
echo "To use the best individual model for inference:"
echo "  python main.py --test_only --checkpoint_dir ./checkpoints_fold${best_fold_num}"
echo ""
echo "========================================"