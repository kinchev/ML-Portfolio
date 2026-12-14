# Authentication runbook

Access tokens expire after 60 minutes of inactivity. A valid refresh token can request a new access token for up to 14 days after login. A password reset revokes all existing refresh tokens and active sessions.

After five failed password attempts, the account is locked for 15 minutes. Support agents cannot bypass this lock. Users can wait or complete the verified password reset flow.

For single sign-on failures, first check whether the identity provider and application clocks differ by more than five minutes. The customer administrator should also confirm that the SAML certificate has not expired. Never ask a customer to send a password or one-time code to support.
