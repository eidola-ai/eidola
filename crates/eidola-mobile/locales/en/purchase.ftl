# Adding credit (src/ui/purchase.rs). The plan rows' words are in the
# shared catalogue (plans.ftl).

purchase-title = Add credit
purchase-intro = Choose a plan or buy credit once. Subscription credits last their billing period; one-time purchases last a year. Unused, unexpired credits are refundable on request until the app converts them into anonymous spend credentials. It may convert up to $2 as soon as credit arrives, and more as you use Eidola. Converted credit can’t be refunded and expires within ten weeks.
# Where the checkout happens — worth saying before the browser opens.
purchase-checkout-note = Checkout opens in your browser, outside this app, and the credit lands on this account. Come back here when you’re done.
purchase-subscribed-note = This account already has a subscription — manage it from Account. You can still add one-time credit here.
purchase-failed = Couldn’t load the plans. { $reason }
purchase-opened = Checkout is open in your browser. Your balance is read again when you come back.

# A checkout the server refused because the account has not agreed to the current terms.
purchase-terms-required = Checkout was refused: this account hasn’t agreed to the current terms. Review and agree to them, then try again.
purchase-review-terms = Review the terms…
