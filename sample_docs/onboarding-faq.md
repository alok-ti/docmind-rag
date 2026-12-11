# Engineering Onboarding FAQ

## How do I get access?
Your manager submits the identity and repository access request. Complete security training and enroll a hardware-backed second factor before production access is considered. Access is role-based and reviewed quarterly.

## How do I run services locally?
Install Docker and the versions listed in each repository. Start local dependencies with Docker Compose and use sample data rather than exporting production records. Ask your onboarding buddy for the development secrets process; never share secrets in chat.

## Who can approve my changes?
A code owner must review changes to protected services. The author is responsible for passing automated checks and writing a rollback plan for production-impacting changes. Your onboarding buddy can help identify the right reviewer.
