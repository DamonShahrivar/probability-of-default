## Data Dictionary

This project uses a Klarna Pay Later loans dataset where each row represents a single loan. Below are the available fields and their meanings.

| Feature | Definition |
| --- | --- |
| `loan_id` | A random, distinct ID for the loan. |
| `loan_issue_date` | The date the loan was issued. |
| `loan_amount` | The value of the loan being underwritten (i.e. the purchase amount financed by Pay Later). |
| `amount_outstanding_14d` | How much of the loan remained unpaid 14 days after the loan was issued. |
| `amount_outstanding_21d` | How much of the loan remained unpaid 21 days after the loan was issued. |
| `card_expiry_month` | The month the consumer’s payment card will expire. |
| `card_expiry_year` | The year the consumer’s payment card will expire. |
| `existing_klarna_debt` | How much the consumer already owed to Klarna at the time the loan was issued. |
| `num_active_loans` | The number of loans the consumer needed to repay at the time the loan was issued. |
| `days_since_first_loan` | How many days had passed since the consumer’s first loan, as of the time the current loan was issued. |
| `new_exposure_7d` | How much Klarna had lent the consumer 7 days before the loan was issued. |
| `new_exposure_14d` | How much Klarna had lent the consumer 14 days before the loan was issued. |
| `num_confirmed_payments_3m` | How many repayments towards other loans the consumer had made 3 months before the loan was issued. |
| `num_confirmed_payments_6m` | How many repayments towards other loans the consumer had made 6 months before the loan was issued. |
| `num_failed_payments_3m` | How many repayments towards other loans the consumer had missed 3 months before the loan was issued. |
| `num_failed_payments_6m` | How many repayments towards other loans the consumer had missed 6 months before the loan was issued. |
| `num_failed_payments_1y` | How many repayments towards other loans the consumer had missed 1 year before the loan was issued. |
| `amount_repaid_14d` | How much the consumer had repaid in the 14 days before the loan was issued. |
| `amount_repaid_1m` | How much the consumer had repaid in the month before the loan was issued. |
| `amount_repaid_3m` | How much the consumer had repaid in the 3 months before the loan was issued. |
| `amount_repaid_6m` | How much the consumer had repaid in the 6 months before the loan was issued. |
| `amount_repaid_1y` | How much the consumer had repaid in the year before the loan was issued. |
| `merchant_group` | Categorical feature describing the merchant where the consumer is shopping (coarse grouping). |
| `merchant_category` | Categorical feature describing the merchant where the consumer is shopping (more granular category). |

The modeling task is to predict the probability that a given loan will **default**, i.e. the consumer ultimately fails to repay the Pay Later loan and it ends up in debt collection / written off.

