"""
============================================================
AI Agent MVP - Resume Processor
============================================================
Specialized processing for resume documents to improve RAG
retrieval for questions like:
- "What is {name}'s current company?"
- "What are {name}'s skills?"
- "How to contact {name}?"

This creates:
1. Context-enriched documents (header with name/company)
2. Synthetic Q&A pairs for common questions
============================================================
"""

import re
import logging
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ResumeInfo:
    """Structured information extracted from a resume."""
    candidate_name: str
    current_company: Optional[str] = None
    current_role: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    skills: Optional[str] = None
    experience_years: Optional[str] = None
    education: Optional[str] = None
    location: Optional[str] = None


class ResumeProcessor:
    """
    Process resume documents for better RAG retrieval.
    
    Features:
    1. Extracts candidate name, company, role, contact info
    2. Adds context headers to content
    3. Creates synthetic Q&A pairs for common questions
    
    Usage:
        processor = ResumeProcessor()
        enriched_docs = processor.process(content, source_path)
    """
    
    # Common job titles to look for
    COMMON_TITLES = [
        'Solution Architect', 'Software Engineer', 'Senior Engineer',
        'Staff Engineer', 'Principal Engineer', 'Tech Lead',
        'Engineering Manager', 'Developer', 'Full Stack',
        'Backend', 'Frontend', 'DevOps', 'SRE', 'Data Scientist',
        'Data Engineer', 'ML Engineer', 'AI Engineer',
        'Product Manager', 'Project Manager', 'Scrum Master',
        'Analyst', 'Consultant', 'Director', 'VP', 'CTO', 'CEO'
    ]
    
    # Companies to detect (add common ones)
    KNOWN_COMPANIES = [
        'BOLD', 'Google', 'Microsoft', 'Amazon', 'Apple', 'Meta',
        'Facebook', 'Netflix', 'Uber', 'Lyft', 'Airbnb', 'Twitter',
        'LinkedIn', 'Salesforce', 'Oracle', 'IBM', 'Yodlee', 'Infosys',
        'TCS', 'Wipro', 'Cognizant', 'Accenture', 'Deloitte', 'PwC'
    ]
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def process(self, content: str, source: str, metadata: dict = None) -> Tuple[str, dict, List[dict]]:
        """
        Process resume content and return enriched data.
        
        Args:
            content: Raw resume text content
            source: Source file path
            metadata: Optional existing metadata
            
        Returns:
            Tuple of:
            - enriched_content: Content with context header
            - enriched_metadata: Metadata with extracted info
            - qa_documents: List of Q&A document dicts
        """
        # Extract structured information
        info = self.extract_info(content)
        
        self.logger.info(f"Extracted resume info for: {info.candidate_name}")
        if info.current_company:
            self.logger.info(f"  Current company: {info.current_company}")
        if info.current_role:
            self.logger.info(f"  Current role: {info.current_role}")
        
        # Create context header
        context_header = self._create_context_header(info)
        enriched_content = context_header + content
        
        # Create enriched metadata
        enriched_metadata = metadata.copy() if metadata else {}
        enriched_metadata.update({
            "type": "resume",
            "candidate_name": info.candidate_name,
            "current_company": info.current_company or "",
            "current_role": info.current_role or "",
            "email": info.email or "",
            "skills": (info.skills or "")[:200],  # Truncate for metadata
        })
        
        # Create Q&A documents
        qa_documents = self._create_qa_documents(info, source)
        
        return enriched_content, enriched_metadata, qa_documents
    
    def extract_info(self, content: str) -> ResumeInfo:
        """
        Extract structured information from resume content.
        
        Args:
            content: Raw resume text
            
        Returns:
            ResumeInfo dataclass with extracted fields
        """
        return ResumeInfo(
            candidate_name=self._extract_name(content),
            current_company=self._extract_current_company(content),
            current_role=self._extract_current_role(content),
            email=self._extract_email(content),
            phone=self._extract_phone(content),
            skills=self._extract_skills(content),
            experience_years=self._extract_experience_years(content),
            education=self._extract_education(content),
            location=self._extract_location(content)
        )
    
    def _extract_name(self, content: str) -> str:
        """Extract candidate name (usually first line)."""
        lines = content.strip().split('\n')
        if not lines:
            return "Unknown Candidate"
        
        first_line = lines[0].strip()
        
        # Remove common suffixes
        first_line = re.sub(r'\s*\|.*$', '', first_line)  # Remove | and after
        first_line = re.sub(r'\S+@\S+', '', first_line)    # Remove email
        first_line = re.sub(r'[\+\d\-\(\)\s]{10,}', '', first_line)  # Remove phone
        first_line = re.sub(r'https?://\S+', '', first_line)  # Remove URLs
        
        name = first_line.strip()
        
        # Validate it looks like a name (2-4 words, capitalized)
        words = name.split()
        if 1 <= len(words) <= 5 and all(w[0].isupper() for w in words if w):
            return name
        
        # Fallback: try to find a name pattern
        name_match = re.search(r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', content)
        if name_match:
            return name_match.group(1)
        
        return name or "Unknown Candidate"
    
    def _extract_current_company(self, content: str) -> Optional[str]:
        """Extract current company from resume."""
        # Pattern 1: "at COMPANY (Current)" or "(Current)"
        patterns = [
            r'(?:at|@)\s+([A-Z][A-Za-z0-9\.\s&]+?)[\s]*\(?[Cc]urrent\)?',
            r'([A-Z][A-Za-z0-9\.\s&]+?)\s*\|\s*[Cc]urrent',
            r'([A-Z][A-Za-z0-9\.\s&]+?)\s*[-–]\s*[Pp]resent',
            r'([A-Z][A-Za-z0-9\.\s&]+?)\s*\(\s*[Pp]resent\s*\)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content)
            if match:
                company = match.group(1).strip()
                # Clean up
                company = re.sub(r'\s*(Inc|LLC|Ltd|Corp|\.com)\.?$', '', company, flags=re.IGNORECASE)
                if len(company) > 2 and len(company) < 50:
                    return company
        
        # Try to find known companies
        for company in self.KNOWN_COMPANIES:
            if re.search(rf'\b{company}\b', content, re.IGNORECASE):
                # Check if it's near "current" or "present"
                pattern = rf'{company}.{{0,50}}(?:current|present)'
                if re.search(pattern, content, re.IGNORECASE):
                    return company
        
        return None
    
    def _extract_current_role(self, content: str) -> Optional[str]:
        """Extract current job title."""
        # Look for titles near the top of resume or marked as current
        for title in self.COMMON_TITLES:
            # Check if title appears near "current" or at the beginning
            pattern = rf'([A-Za-z\s]*{title}[A-Za-z\s]*).*?(?:current|present|\d{{4}}\s*[-–]\s*(?:present|\d{{4}}))'
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                role = match.group(1).strip()
                # Clean up
                role = re.sub(r'\s+', ' ', role)
                if 3 < len(role) < 60:
                    return role
        
        # Fallback: look for title pattern in first few lines
        lines = content.split('\n')[:10]
        for line in lines:
            for title in self.COMMON_TITLES:
                if title.lower() in line.lower():
                    # Extract the full title phrase
                    match = re.search(rf'([A-Za-z\s]*{title}[A-Za-z\s]*)', line, re.IGNORECASE)
                    if match:
                        return match.group(1).strip()
        
        return None
    
    def _extract_email(self, content: str) -> Optional[str]:
        """Extract email address."""
        match = re.search(r'[\w\.\-\+]+@[\w\.\-]+\.[a-zA-Z]{2,}', content)
        return match.group(0) if match else None
    
    def _extract_phone(self, content: str) -> Optional[str]:
        """Extract phone number."""
        # International format
        match = re.search(r'\+?[\d\s\-\(\)]{10,15}', content)
        if match:
            phone = match.group(0).strip()
            # Validate it has enough digits
            digits = re.sub(r'\D', '', phone)
            if len(digits) >= 10:
                return phone
        return None
    
    def _extract_skills(self, content: str) -> Optional[str]:
        """Extract skills section."""
        patterns = [
            r'(?:Technical\s+)?Skills[:\s]*(.+?)(?:\n\n|\n[A-Z])',
            r'Core\s+Competencies[:\s]*(.+?)(?:\n\n|\n[A-Z])',
            r'Technologies[:\s]*(.+?)(?:\n\n|\n[A-Z])',
            r'Expertise[:\s]*(.+?)(?:\n\n|\n[A-Z])',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE | re.DOTALL)
            if match:
                skills = match.group(1).strip()
                # Clean up
                skills = re.sub(r'\s+', ' ', skills)
                return skills[:500]  # Limit length
        
        return None
    
    def _extract_experience_years(self, content: str) -> Optional[str]:
        """Extract years of experience."""
        patterns = [
            r'(\d+)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience',
            r'experience[:\s]*(\d+)\+?\s*(?:years?|yrs?)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                return f"{match.group(1)}+ years"
        
        return None
    
    def _extract_education(self, content: str) -> Optional[str]:
        """Extract education info."""
        patterns = [
            r'(B\.?Tech|B\.?S\.?|M\.?S\.?|M\.?Tech|Ph\.?D\.?|MBA)[^,\n]*(?:in\s+)?([^,\n]{3,50})?',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                return match.group(0).strip()
        
        return None
    
    def _extract_location(self, content: str) -> Optional[str]:
        """Extract location."""
        # Look for city, country patterns
        patterns = [
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?),\s*(India|USA|UK|Canada|Germany|Australia)',
            r'(Remote|Hybrid)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content)
            if match:
                return match.group(0)
        
        return None
    
    def _create_context_header(self, info: ResumeInfo) -> str:
        """Create a context header with key information."""
        lines = [
            f"[RESUME - {info.candidate_name}]",
            f"Candidate Name: {info.candidate_name}",
        ]
        
        if info.current_role:
            lines.append(f"Current Role: {info.current_role}")
        if info.current_company:
            lines.append(f"Current Company: {info.current_company}")
        if info.email:
            lines.append(f"Email: {info.email}")
        if info.phone:
            lines.append(f"Phone: {info.phone}")
        if info.location:
            lines.append(f"Location: {info.location}")
        if info.experience_years:
            lines.append(f"Experience: {info.experience_years}")
        
        lines.append("---\n")
        
        return "\n".join(lines)
    
    def _create_qa_documents(self, info: ResumeInfo, source: str) -> List[dict]:
        """Create synthetic Q&A documents for common questions."""
        qa_docs = []
        name = info.candidate_name
        
        # Company Q&A
        if info.current_company:
            qa_docs.append({
                "content": f"""Question: What is {name}'s current company?
Answer: {name} currently works at {info.current_company}.

Question: Where does {name} work?
Answer: {name} is employed at {info.current_company}.

Question: What company does {name} work for?
Answer: {name} works for {info.current_company}.

Question: {name} current employer
Answer: {name}'s current employer is {info.current_company}.""",
                "metadata": {
                    "type": "resume_qa",
                    "candidate_name": name,
                    "question_type": "company"
                },
                "source": source,
                "doc_type": "resume_qa"
            })
        
        # Role Q&A
        if info.current_role:
            qa_docs.append({
                "content": f"""Question: What is {name}'s job title?
Answer: {name}'s current role is {info.current_role}.

Question: What does {name} do?
Answer: {name} works as a {info.current_role}.

Question: What is {name}'s position?
Answer: {name}'s position is {info.current_role}.

Question: {name} job title
Answer: {name} is a {info.current_role}.""",
                "metadata": {
                    "type": "resume_qa",
                    "candidate_name": name,
                    "question_type": "role"
                },
                "source": source,
                "doc_type": "resume_qa"
            })
        
        # Contact Q&A
        if info.email or info.phone:
            contact_info = []
            if info.email:
                contact_info.append(f"email: {info.email}")
            if info.phone:
                contact_info.append(f"phone: {info.phone}")
            contact_str = " and ".join(contact_info)
            
            qa_docs.append({
                "content": f"""Question: How to contact {name}?
Answer: You can reach {name} via {contact_str}.

Question: What is {name}'s email?
Answer: {name}'s email is {info.email or 'not available'}.

Question: What is {name}'s phone number?
Answer: {name}'s phone number is {info.phone or 'not available'}.

Question: {name} contact information
Answer: {name}'s contact: {contact_str}.""",
                "metadata": {
                    "type": "resume_qa",
                    "candidate_name": name,
                    "question_type": "contact"
                },
                "source": source,
                "doc_type": "resume_qa"
            })
        
        # Skills Q&A
        if info.skills:
            qa_docs.append({
                "content": f"""Question: What are {name}'s skills?
Answer: {name}'s skills include: {info.skills}

Question: What technologies does {name} know?
Answer: {name} has expertise in: {info.skills}

Question: {name} technical skills
Answer: {name}'s technical skills: {info.skills}""",
                "metadata": {
                    "type": "resume_qa",
                    "candidate_name": name,
                    "question_type": "skills"
                },
                "source": source,
                "doc_type": "resume_qa"
            })
        
        # Experience Q&A
        if info.experience_years:
            qa_docs.append({
                "content": f"""Question: How many years of experience does {name} have?
Answer: {name} has {info.experience_years} of experience.

Question: {name} experience
Answer: {name} has {info.experience_years} of professional experience.""",
                "metadata": {
                    "type": "resume_qa",
                    "candidate_name": name,
                    "question_type": "experience"
                },
                "source": source,
                "doc_type": "resume_qa"
            })
        
        return qa_docs


def detect_resume(content: str, filename: str) -> bool:
    """
    Detect if a document is likely a resume.
    
    Args:
        content: Document content
        filename: Filename
        
    Returns:
        True if document appears to be a resume
    """
    # Check filename hints
    resume_keywords = ['resume', 'cv', 'curriculum']
    if any(kw in filename.lower() for kw in resume_keywords):
        return True
    
    # Check content patterns
    resume_patterns = [
        r'experience|skills|education|employment',
        r'\d+\+?\s*years?\s+(?:of\s+)?experience',
        r'(?:bachelor|master|phd|b\.?tech|m\.?tech)',
        r'(?:software|engineer|developer|architect|manager)',
    ]
    
    matches = sum(1 for p in resume_patterns if re.search(p, content, re.IGNORECASE))
    return matches >= 2
