# Initial training dataset for the Naive Bayes spam classifier.
# It contains a mix of "spam" and "ham" (safe) emails with typical trigger words.

INITIAL_DATASET = [
    # --- SPAM EMAILS ---
    {
        "category": "spam",
        "text": "CONGRATULATIONS! You have been selected as the winner of our annual lottery. Claim your price of $1,000,000 cash now! Reply with your bank details to claim."
    },
    {
        "category": "spam",
        "text": "URGENT: Your account has been suspended due to suspicious activity. Click here to verify your identity and restore access immediately. Failure to do so will result in permanent closure."
    },
    {
        "category": "spam",
        "text": "Get rich quick with Bitcoin! Guarantee 500% returns in just 24 hours. Sign up now and start trading cryptocurrency with zero risk. Special offer expires tonight!"
    },
    {
        "category": "spam",
        "text": "Buy cheap pills online without a prescription. Fast shipping worldwide. Huge discounts on medications. Click this link to browse our catalog today."
    },
    {
        "category": "spam",
        "text": "Work from home and earn over $5,000 a week. No experience needed. Flexible hours. All you need is an internet connection. Submit your application today!"
    },
    {
        "category": "spam",
        "text": "Re: Your loan application has been approved! Low interest rates, no credit checks. Get funds deposited in your account within 24 hours. Apply now before rates rise."
    },
    {
        "category": "spam",
        "text": "EXCLUSIVE OFFER: Get 90% off all designer watches and handbags. Free shipping on your first order. Buy now, limited stock available!"
    },
    {
        "category": "spam",
        "text": "Dear Winner, you have won a free Apple iPad. Complete this quick 2-minute survey to claim your reward. Hurry, only 5 rewards left for today."
    },
    {
        "category": "spam",
        "text": "Hello! I am a prince from Nigeria and I need your help to transfer $20 million out of my country. You will receive 30% of the funds as a reward for your assistance."
    },
    {
        "category": "spam",
        "text": "Improve your search engine rankings today! We offer cheap SEO services starting at just $49. Increase website traffic and get more sales guaranteed."
    },
    {
        "category": "spam",
        "text": "Attention shopper: Your Amazon package is waiting. Click this link to confirm your delivery address and pay the outstanding $1.50 shipping fee."
    },
    {
        "category": "spam",
        "text": "Double your money in 3 days! Private investment club opening up for new members. Minimal deposit required. Secret stock tips and crypto advice inside."
    },
    {
        "category": "spam",
        "text": "Lose weight fast with this one simple trick! No exercise, no diet. Natural herbal supplement melt fat away. Click here to buy now at a discount."
    },
    {
        "category": "spam",
        "text": "Claim your free Walmart gift card worth $500! Just enter your mobile number and email to win instantly. Offer valid for the next 10 minutes only."
    },
    {
        "category": "spam",
        "text": "HOT deals on luxury holiday packages. Fly to Maldives for only $199. Limited seats left, click to book your dream vacation now."
    },
    {
        "category": "spam",
        "text": "Urgent security update required for your Netflix account. Update your payment details to avoid subscription cancellation. Click to log in securely."
    },
    {
        "category": "spam",
        "text": "Earn money by simply watching videos. $0.50 per minute watched. Join our online community today. Payouts through Paypal daily."
    },
    {
        "category": "spam",
        "text": "Refinance your mortgage today! Save thousands on your monthly payments. Low fixed interest rate. Free consultation, no obligation to sign up."
    },
    {
        "category": "spam",
        "text": "Free trial! Try our premium streaming service for 30 days. Access to thousands of movies and TV shows. No credit card required, cancel anytime."
    },
    {
        "category": "spam",
        "text": "ALERT: Your package from FedEx could not be delivered due to incorrect address. Please verify your address details by clicking here to reschedule."
    },
    {
        "category": "spam",
        "text": "Make passive income online. Join our affiliate network and earn commission on every sale. Easy setup, start earning from home today."
    },
    {
        "category": "spam",
        "text": "Get your degree online in just 6 months. High salary jobs guaranteed. Fully accredited universities. Click here to choose your course."
    },
    {
        "category": "spam",
        "text": "Special promotional offer for business owners. Get a business loan up to $250k with no collateral. Quick approval process, apply inside."
    },
    {
        "category": "spam",
        "text": "Unclaimed funds matching your name. You have $12,450 waiting in an escrow account. Confirm your identity to withdraw the cash."
    },
    {
        "category": "spam",
        "text": "Your computer is infected with viruses! Clean your PC immediately using our security software. Click download to secure your files."
    },

    # --- HAM (SAFE) EMAILS ---
    {
        "category": "ham",
        "text": "Hi Team, let's schedule a meeting tomorrow at 10 AM to discuss the project roadmap and Q3 deliverables. Let me know if that works for everyone."
    },
    {
        "category": "ham",
        "text": "Dear John, please find attached the invoice for the services rendered in June. Please review and process the payment by the end of the week. Thanks!"
    },
    {
        "category": "ham",
        "text": "Hey, are we still meeting for dinner tonight? Let me know the restaurant details and the time so I can plan my travel. See you soon!"
    },
    {
        "category": "ham",
        "text": "Hi Rahul, your GitHub pull request #145 has been approved and merged into the main branch. Let us know if you want to tackle the next issue."
    },
    {
        "category": "ham",
        "text": "Subject: Weekly Newsletter - Tech Bytes. Here is your summary of the top news in technology, programming, and software engineering for this week."
    },
    {
        "category": "ham",
        "text": "Your flight reservation with Delta Airlines is confirmed. Flight DL452 will depart from Seattle at 8:30 AM on Thursday. You can check in online now."
    },
    {
        "category": "ham",
        "text": "Hi mom, I will be visiting you this weekend. I'll take the train on Friday evening and should arrive around 7 PM. Looking forward to seeing you!"
    },
    {
        "category": "ham",
        "text": "Thank you for subscribing to our library newsletter. Here is the list of new books, research articles, and events happening in our community this month."
    },
    {
        "category": "ham",
        "text": "Dear applicant, thank you for your interest in the Software Engineer position. We have reviewed your resume and would like to invite you for an interview."
    },
    {
        "category": "ham",
        "text": "Hi David, can you please review the slides for the client presentation? I need to send them the final version by tomorrow afternoon. Thanks, Sarah."
    },
    {
        "category": "ham",
        "text": "Your booking at the Hilton Hotel is confirmed. Check-in is on July 10 at 3 PM and check-out is on July 14 at 11 AM. Thank you for choosing us."
    },
    {
        "category": "ham",
        "text": "Hey team, the server maintenance is scheduled for Sunday between 2 AM and 4 AM. Expect brief downtime during this period. Let me know of any concerns."
    },
    {
        "category": "ham",
        "text": "Hi, just a reminder that your library book 'Introduction to Machine Learning' is due in 3 days. You can renew it online if you need more time."
    },
    {
        "category": "ham",
        "text": "Hi Alex, here is the shared folder link with all the design assets for the website project. Let me know if you need any additional files."
    },
    {
        "category": "ham",
        "text": "Dear Customer, thank you for your purchase. Your order #84920 has been shipped and is expected to arrive on Wednesday. Track your package details here."
    },
    {
        "category": "ham",
        "text": "Hi team, congratulations on a successful product launch! The feedback from our early users has been extremely positive. Great effort from everyone!"
    },
    {
        "category": "ham",
        "text": "Hey, can you send me the recipe for the chocolate cake you made last week? Everyone loved it and I want to try making it this weekend."
    },
    {
        "category": "ham",
        "text": "Subject: Notes from today's sync. We discussed the bug fixes needed for release v1.2, updated the task list, and assigned ownership for the documentation."
    },
    {
        "category": "ham",
        "text": "Hi Mark, I looked over the budget draft. It looks solid, but we might want to allocate a bit more for marketing in Q4. Let's discuss it in our sync."
    },
    {
        "category": "ham",
        "text": "Hi all, please note that the office will be closed on Friday for the public holiday. Have a wonderful long weekend and see you on Monday."
    },
    {
        "category": "ham",
        "text": "Hey, I left my keys at your apartment yesterday. Did you happen to find them on the kitchen table or the couch? Let me know so I can pick them up."
    },
    {
        "category": "ham",
        "text": "Dear alumni, join us for the annual university reunion on October 15. Reconnect with old friends, network with graduates, and enjoy dinner on campus."
    },
    {
        "category": "ham",
        "text": "Hi, your RSVP for the web development workshop is confirmed. The event starts tomorrow at 6 PM in Room 402. Looking forward to your participation."
    },
    {
        "category": "ham",
        "text": "Hello, could you please forward me the contact info of the plumber you recommended? I have a small leak in my bathroom that needs fixing."
    },
    {
        "category": "ham",
        "text": "Hi team, please complete the annual employee feedback survey by Friday. Your feedback is completely anonymous and helps us improve our workplace."
    }
]
