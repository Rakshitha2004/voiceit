# VoiceIT

**Real-time sign language captions and optional speech for Google Meet**

VoiceIT is a Chrome extension in development for people who use Indian Sign Language (ISL). The goal is to let a signer participate in a Google Meet conversation while other participants read English captions or hear optional synthesised speech. Only the signer should need to install VoiceIT.

> **Phase 0 · Feasibility testing**  
> The current prototype displays scripted captions. Sign recognition, speech output and the Chrome extension are planned. Live delivery through Google Meet still needs verification.

## The meeting experience

Imagine a colleague sharing a screen and moving through slides too quickly. A signer wants to ask them to slow down before they move on.

1. The signer follows the presenter using Google Meet’s built-in speech captions.
2. The signer signs a request. VoiceIT recognises the supported request locally and displays “Please slow down” on the outgoing video.
3. The presenter reads the request on the signer’s video tile. If the signer has enabled speech, the presenter also hears it.

This is the intended experience. The first recognition pilot will focus on five short, isolated requests and responses selected with fluent ISL users. Translating continuous conversation is a longer-term research goal.

## Roadmap

- [x] Draft product requirements and build a simulated caption overlay.
- [ ] Verify remote caption readability in Google Meet.
- [ ] Review the proposed workflow and vocabulary with fluent ISL users.
- [ ] Confirm dataset permissions and train a five-intent baseline.
- [ ] Measure recognition accuracy, false captions and end-to-end delay.
- [ ] Connect extension controls to local recognition and video output.
- [ ] Prototype optional speech and verify that other participants can hear it.

## License

No open-source license has been granted. Please contact the repository owner before reusing, modifying or distributing the code, including for commercial purposes.
