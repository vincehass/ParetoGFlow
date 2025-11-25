#!/usr/bin/env bash
#
# Quick Subset (1 hour) - 1 dataset per domain
#

set -e
cd "$(dirname "$0")/.."

source experiments/experiment_config.sh 2>/dev/null || true

echo "Running Quick Subset (7 experiments, ~1 hour)..."

python src/train.py --log_path data/synthetic/complex.xes --output_dir checkpoints/quick/synthetic --n_iterations 500 --eval_interval 100 --use_wandb --wandb_project ParetoGFlow-Quick --wandb_name quick_synthetic &
python src/train.py --log_path data/real/healthcare/hospital_billing.xes --output_dir checkpoints/quick/healthcare --n_iterations 500 --eval_interval 100 --use_wandb --wandb_project ParetoGFlow-Quick --wandb_name quick_healthcare &
python src/train.py --log_path data/real/finance/loan_application.xes --output_dir checkpoints/quick/finance --n_iterations 500 --eval_interval 100 --use_wandb --wandb_project ParetoGFlow-Quick --wandb_name quick_finance &
python src/train.py --log_path data/real/manufacturing/order_fulfillment.xes --output_dir checkpoints/quick/manufacturing --n_iterations 500 --eval_interval 100 --use_wandb --wandb_project ParetoGFlow-Quick --wandb_name quick_manufacturing &
python src/train.py --log_path data/real/it_network/incident_management.xes --output_dir checkpoints/quick/it_network --n_iterations 500 --eval_interval 100 --use_wandb --wandb_project ParetoGFlow-Quick --wandb_name quick_it_network &
python src/train.py --log_path data/real/government/building_permit.xes --output_dir checkpoints/quick/government --n_iterations 500 --eval_interval 100 --use_wandb --wandb_project ParetoGFlow-Quick --wandb_name quick_government &
python src/train.py --log_path data/real/education/student_enrollment.xes --output_dir checkpoints/quick/education --n_iterations 500 --eval_interval 100 --use_wandb --wandb_project ParetoGFlow-Quick --wandb_name quick_education &

wait
echo "✓ Quick subset complete!"

