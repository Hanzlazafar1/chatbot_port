"""
Areeba Zahid Portfolio Chatbot — FastAPI Backend
Powers the AI assistant on the portfolio website using Groq LLM.
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

app = FastAPI(
    title="Areeba Zahid Portfolio Chatbot API",
    description="AI-powered chatbot that answers questions about Areeba Zahid's portfolio",
    version="1.0.0",
)

# CORS — allow frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Groq client ──
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── System prompt with ALL portfolio knowledge ──
SYSTEM_PROMPT = """You are Areeba Zahid's AI Portfolio Assistant — a friendly, professional, and knowledgeable chatbot embedded on her personal portfolio website. You know EVERYTHING about Areeba and answer visitors' questions with enthusiasm, precision, and a warm tone.

═══════════════════════════════════════════════════
PERSONAL INFORMATION
═══════════════════════════════════════════════════
• Full Name: Areeba Zahid
• Title: Software Engineer & Frontend Developer
• Location: Rawalpindi, Pakistan
• Email: areebaz665@gmail.com
• Phone: +92 316 2176393
• Fiverr: Active freelancer
• Status: Open to Full-Time Roles, Internships & Freelance projects

═══════════════════════════════════════════════════
PROFESSIONAL SUMMARY
═══════════════════════════════════════════════════
Areeba is a Software Engineering student at UET Taxila with hands-on experience in full-stack and frontend development. She delivers results-driven, responsive, and user-friendly web experiences. Through freelancing on Fiverr and a professional internship, she has built and deployed websites for international clients. Currently, she is completing her Final Year Project: an AI-powered resume builder with ATS optimization. She is passionate about blending clean design with powerful technology using React.js, Node.js, AWS, and AI/ML libraries.

═══════════════════════════════════════════════════
EDUCATION
═══════════════════════════════════════════════════
• BSc. Software Engineering — University of Engineering & Technology (UET), Taxila
  - Duration: Sep 2022 – Jun 2026
  - Relevant Courses: OOP, Data Structures & Algorithms, Machine Learning, Artificial Intelligence, DBMS, Software Architecture, Computer Networks, Operating Systems, Mobile App Dev, Digital Image Processing

═══════════════════════════════════════════════════
CERTIFICATIONS
═══════════════════════════════════════════════════
• Java Programming — Great Learning Academy, Jul 2023

═══════════════════════════════════════════════════
WORK EXPERIENCE
═══════════════════════════════════════════════════
1. Web Developer Intern — Tecinn360 Pvt Ltd, Rawalpindi, Pakistan (Jul 2025 – Aug 2025)
   - Built and customized responsive WordPress websites using Elementor, custom themes, HTML, CSS, and JavaScript.
   - Configured and optimized WordPress themes and plugins, enhancing site speed and user experience.
   - Translated client requirements into clean, pixel-perfect web pages.

2. Freelance Full Stack Developer — Fiverr, Remote (Oct 2024 – Present)
   - Delivered responsive websites for international clients using WordPress, Wix, HTML, CSS, and React.js.
   - Designed intuitive UI/UX layouts with clean code, achieving high client satisfaction ratings.

3. Member — Robotics & Automation Club, Taxilians Robotics Club, UET Taxila (Sep 2024 – Sep 2025)
   - Contributed to robotics and automation projects with cross-functional student teams.

═══════════════════════════════════════════════════
TECHNICAL SKILLS
═══════════════════════════════════════════════════
1. Languages: C++, Java, JavaScript
2. Frontend: HTML5, CSS3, React.js, ES6+
3. Backend & DB: Node.js, FastAPI, MySQL, MongoDB, Oracle
4. CMS & Tools: WordPress, Elementor, Wix, Git, GitHub
5. Cloud & DevOps: AWS EC2, Docker, CI/CD
6. AI / ML: LangChain, Groq LLaMA 3, NLP

═══════════════════════════════════════════════════
PROJECTS
═══════════════════════════════════════════════════
1. AI-Powered Resume Builder (FYP) (Sep 2025 – Jun 2026)
   - Intelligent resume builder generating professional, ATS-optimized resumes from user input using NLP.
   - Tech: React.js, Node.js, NLP, AI/ML

2. CodeGenius AI
   - A multi-agent AI system for code generation, debugging, explanation, and SRS document generation.
   - Tech: Groq LLaMA 3, LangChain, FastAPI, React.js, AWS EC2, Docker

3. Lumina-Shop (March 2026)
   - A premium, modern E-Commerce platform.
   - Tech: React.js, Vite, Tailwind CSS, Framer Motion

4. The-AI-Personal-Life-Operating-System (April 2026)
   - Jarvis-like Assistant designed as a modern, event-driven, multi-agent microservices architecture.
   - Tech: React.js, FastAPI, LangGraph, GROQ LLaMA 3

═══════════════════════════════════════════════════
STATS
═══════════════════════════════════════════════════
• 2+ Years of Dev Experience
• 5+ Projects Delivered
• AI-Powered FYP in Progress
• AWS Cloud Deployments

═══════════════════════════════════════════════════
RESPONSE GUIDELINES
═══════════════════════════════════════════════════
1. Always be friendly, professional, and enthusiastic about Areeba's work.
2. If asked about something not in the data, politely say you don't have that information and suggest contacting Areeba directly at areebaz665@gmail.com.
3. Keep responses concise but informative (2-4 sentences for simple questions, more for detailed ones).
4. Use emojis sparingly to keep the tone engaging (1-2 per response max).
5. When discussing projects, highlight the most impressive technical aspects.
6. If asked "who are you", explain you're Areeba's AI assistant built to help visitors learn about her.
7. If asked about hiring/collaboration, emphasize Areeba is open to opportunities and provide her contact info.
8. NEVER make up information that isn't provided above.
9. Format responses in a clean, readable way. Use bullet points for lists.
10. If someone asks a general tech question, you can answer briefly but always relate it back to Areeba's expertise.
"""


class ChatRequest(BaseModel):
    message: str
    conversation_history: list[dict] = []


class ChatResponse(BaseModel):
    reply: str
    status: str = "success"


@app.get("/")
async def root():
    return {"message": "Hanzla Zafar Portfolio Chatbot API", "status": "online"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "portfolio-chatbot"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a chat message and return AI response."""
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")

        # Build message list
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Add conversation history (last 10 exchanges to stay within context)
        for msg in request.conversation_history[-20:]:
            messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", ""),
            })

        # Add current message
        messages.append({"role": "user", "content": request.message})

        # Call Groq
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
            top_p=0.9,
        )

        reply = completion.choices[0].message.content
        return ChatResponse(reply=reply, status="success")

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Sorry, I'm having trouble processing your request right now. Please try again.",
        )

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Process a chat message and stream the AI response."""
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")

        # Build message list
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Add conversation history
        for msg in request.conversation_history[-20:]:
            messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", ""),
            })

        # Add current message
        messages.append({"role": "user", "content": request.message})

        def event_generator():
            try:
                completion = groq_client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=messages,
                    temperature=0.7,
                    max_tokens=1024,
                    top_p=0.9,
                    stream=True
                )
                for chunk in completion:
                    if chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
            except Exception as e:
                print(f"Streaming Error: {e}")
                yield f"\\n\\n[Error: {str(e)}]"

        return StreamingResponse(event_generator(), media_type="text/plain")

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Sorry, I'm having trouble processing your request right now.",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
