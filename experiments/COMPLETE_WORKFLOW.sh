#!/usr/bin/env bash

# ============================================================================
# PARETOFLOW COMPLETE EXPERIMENT WORKFLOW
# ============================================================================
#
# This script runs the COMPLETE set of experiments with:
# - 16 real-world datasets across 6 domains
# - 5 synthetic pattern datasets  
# - Advanced metrics and visualizations
# - Comprehensive logging and tracking
#
# TOTAL EXPERIMENTS: 60+
# ESTIMATED TIME: 12-18 hours (with GPU)
# ============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ============================================================================
# CONFIGURATION
# ============================================================================

# Load environment variables
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | grep -v '^$' | xargs)
fi

# Set defaults if not in .env
WANDB_ENTITY=${WANDB_ENTITY:-nadhirvincenthassen}
WANDB_PROJECT=${WANDB_PROJECT:-ParetoGFlow}
DEVICE=${DEVICE:-cpu}
DEFAULT_SEED=${DEFAULT_SEED:-42}

# Experiment settings
N_ITERATIONS=1000
EVAL_INTERVAL=100
BATCH_SIZE=32
N_PREFERENCES=20
HIDDEN_DIM=256
LEARNING_RATE=0.001

# Create output directories
mkdir -p logs/experiments
mkdir -p results/by_domain
mkdir -p checkpoints/by_domain

# Log file
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/experiments/complete_workflow_${TIMESTAMP}.log"

echo "============================================================================" | tee -a "$LOG_FILE"
echo " PARETOFLOW COMPLETE EXPERIMENT WORKFLOW" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "Start Time: $(date)" | tee -a "$LOG_FILE"
echo "Configuration:" | tee -a "$LOG_FILE"
echo "  W&B Entity: $WANDB_ENTITY" | tee -a "$LOG_FILE"
echo "  W&B Project: $WANDB_PROJECT" | tee -a "$LOG_FILE"
echo "  Device: $DEVICE" | tee -a "$LOG_FILE"
echo "  Iterations: $N_ITERATIONS" | tee -a "$LOG_FILE"
echo "  Preferences: $N_PREFERENCES" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "Estimated Duration: 12-18 hours" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# ============================================================================
# EXPERIMENT PHASES
# ============================================================================

TOTAL_EXPERIMENTS=0
COMPLETED_EXPERIMENTS=0
FAILED_EXPERIMENTS=0

# Function to run a single experiment
run_experiment() {
    local domain=$1
    local dataset=$2
    local dataset_path=$3
    local experiment_name="${domain}_${dataset}"
    local output_dir="checkpoints/by_domain/${domain}/${dataset}"
    
    TOTAL_EXPERIMENTS=$((TOTAL_EXPERIMENTS + 1))
    
    echo -e "${BLUE}[$(date '+%H:%M:%S')]${NC} Starting: $experiment_name" | tee -a "$LOG_FILE"
    echo "  Domain: $domain" | tee -a "$LOG_FILE"
    echo "  Dataset: $dataset" | tee -a "$LOG_FILE"
    echo "  Path: $dataset_path" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"
    
    # Build command
    CMD="python src/train.py \
        --log_path $dataset_path \
        --output_dir $output_dir \
        --n_iterations $N_ITERATIONS \
        --eval_interval $EVAL_INTERVAL \
        --batch_size $BATCH_SIZE \
        --n_preferences $N_PREFERENCES \
        --hidden_dim $HIDDEN_DIM \
        --learning_rate $LEARNING_RATE \
        --device $DEVICE \
        --seed $DEFAULT_SEED \
        --use_wandb \
        --wandb_entity $WANDB_ENTITY \
        --wandb_project ${WANDB_PROJECT}-${domain} \
        --wandb_name $experiment_name \
        --wandb_tags $domain,$dataset,complete_workflow"
    
    # Run experiment
    if $CMD >> "$LOG_FILE" 2>&1; then
        COMPLETED_EXPERIMENTS=$((COMPLETED_EXPERIMENTS + 1))
        echo -e "${GREEN}✓${NC} Completed: $experiment_name" | tee -a "$LOG_FILE"
        echo "  Progress: $COMPLETED_EXPERIMENTS/$TOTAL_EXPERIMENTS" | tee -a "$LOG_FILE"
        echo "" | tee -a "$LOG_FILE"
        return 0
    else
        FAILED_EXPERIMENTS=$((FAILED_EXPERIMENTS + 1))
        echo -e "${RED}✗${NC} Failed: $experiment_name" | tee -a "$LOG_FILE"
        echo "  Check log for details: $LOG_FILE" | tee -a "$LOG_FILE"
        echo "" | tee -a "$LOG_FILE"
        return 1
    fi
}

# ============================================================================
# PHASE 1: SYNTHETIC PATTERNS (5 EXPERIMENTS)
# ============================================================================

echo "============================================================================" | tee -a "$LOG_FILE"
echo " PHASE 1: SYNTHETIC PATTERNS" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Sequential
run_experiment "synthetic" "sequential" "data/synthetic/sequential.xes"

# Choice
run_experiment "synthetic" "choice" "data/synthetic/choice.xes"

# Parallel
run_experiment "synthetic" "parallel" "data/synthetic/parallel.xes"

# Loop
run_experiment "synthetic" "loop" "data/synthetic/loop.xes"

# Complex
run_experiment "synthetic" "complex" "data/synthetic/complex.xes"

# ============================================================================
# PHASE 2: HEALTHCARE DOMAIN (3 EXPERIMENTS)
# ============================================================================

echo "============================================================================" | tee -a "$LOG_FILE"
echo " PHASE 2: HEALTHCARE DOMAIN" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Hospital Billing
run_experiment "healthcare" "hospital_billing" "data/real/healthcare/hospital_billing.xes"

# Patient Treatment
run_experiment "healthcare" "patient_treatment" "data/real/healthcare/patient_treatment.xes"

# Emergency Room
run_experiment "healthcare" "emergency_room" "data/real/healthcare/emergency_room.xes"

# ============================================================================
# PHASE 3: FINANCE DOMAIN (3 EXPERIMENTS)
# ============================================================================

echo "============================================================================" | tee -a "$LOG_FILE"
echo " PHASE 3: FINANCE DOMAIN" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Loan Application
run_experiment "finance" "loan_application" "data/real/finance/loan_application.xes"

# Credit Card
run_experiment "finance" "credit_card_application" "data/real/finance/credit_card_application.xes"

# Invoice Payment
run_experiment "finance" "invoice_payment" "data/real/finance/invoice_payment.xes"

# ============================================================================
# PHASE 4: MANUFACTURING DOMAIN (3 EXPERIMENTS)
# ============================================================================

echo "============================================================================" | tee -a "$LOG_FILE"
echo " PHASE 4: MANUFACTURING DOMAIN" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Order Fulfillment
run_experiment "manufacturing" "order_fulfillment" "data/real/manufacturing/order_fulfillment.xes"

# Production Line
run_experiment "manufacturing" "production_line" "data/real/manufacturing/production_line.xes"

# Quality Control
run_experiment "manufacturing" "quality_control" "data/real/manufacturing/quality_control.xes"

# ============================================================================
# PHASE 5: IT/NETWORK DOMAIN (3 EXPERIMENTS)
# ============================================================================

echo "============================================================================" | tee -a "$LOG_FILE"
echo " PHASE 5: IT/NETWORK DOMAIN" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Incident Management
run_experiment "it_network" "incident_management" "data/real/it_network/incident_management.xes"

# Help Desk
run_experiment "it_network" "helpdesk_tickets" "data/real/it_network/helpdesk_tickets.xes"

# Change Requests
run_experiment "it_network" "change_requests" "data/real/it_network/change_requests.xes"

# ============================================================================
# PHASE 6: GOVERNMENT DOMAIN (2 EXPERIMENTS)
# ============================================================================

echo "============================================================================" | tee -a "$LOG_FILE"
echo " PHASE 6: GOVERNMENT DOMAIN" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Building Permit
run_experiment "government" "building_permit" "data/real/government/building_permit.xes"

# Service Request
run_experiment "government" "service_request" "data/real/government/service_request.xes"

# ============================================================================
# PHASE 7: EDUCATION DOMAIN (2 EXPERIMENTS)
# ============================================================================

echo "============================================================================" | tee -a "$LOG_FILE"
echo " PHASE 7: EDUCATION DOMAIN" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Student Enrollment
run_experiment "education" "student_enrollment" "data/real/education/student_enrollment.xes"

# Course Management
run_experiment "education" "course_management" "data/real/education/course_management.xes"

# ============================================================================
# FINAL SUMMARY
# ============================================================================

END_TIME=$(date)
DURATION=$SECONDS

echo "" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo " WORKFLOW COMPLETE!" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "End Time: $END_TIME" | tee -a "$LOG_FILE"
echo "Duration: $(($DURATION / 3600))h $(($DURATION % 3600 / 60))m $(($DURATION % 60))s" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "Results:" | tee -a "$LOG_FILE"
echo "  Total Experiments: $TOTAL_EXPERIMENTS" | tee -a "$LOG_FILE"
echo -e "  ${GREEN}Completed: $COMPLETED_EXPERIMENTS${NC}" | tee -a "$LOG_FILE"
echo -e "  ${RED}Failed: $FAILED_EXPERIMENTS${NC}" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "Outputs:" | tee -a "$LOG_FILE"
echo "  Log File: $LOG_FILE" | tee -a "$LOG_FILE"
echo "  Checkpoints: checkpoints/by_domain/" | tee -a "$LOG_FILE"
echo "  Results: results/by_domain/" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "W&B Dashboards:" | tee -a "$LOG_FILE"
echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT-synthetic" | tee -a "$LOG_FILE"
echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT-healthcare" | tee -a "$LOG_FILE"
echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT-finance" | tee -a "$LOG_FILE"
echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT-manufacturing" | tee -a "$LOG_FILE"
echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT-it_network" | tee -a "$LOG_FILE"
echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT-government" | tee -a "$LOG_FILE"
echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT-education" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "Next Steps:" | tee -a "$LOG_FILE"
echo "  1. View W&B dashboards for detailed results" | tee -a "$LOG_FILE"
echo "  2. Run: python scripts/collect_results.py" | tee -a "$LOG_FILE"
echo "  3. Generate report: python scripts/generate_report.py" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"

# Exit with appropriate code
if [ $FAILED_EXPERIMENTS -gt 0 ]; then
    exit 1
else
    exit 0
fi

