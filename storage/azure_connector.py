"""
============================================================
AI Agent MVP - Azure Blob Storage Connector
============================================================
Handles connection, download, and sync with Azure Blob Storage
============================================================
"""

import os
import json
import logging
from typing import Optional, Dict, Any, List, Generator
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class BlobInfo:
    """Information about a blob"""
    name: str
    size: int
    last_modified: datetime
    content_type: str
    metadata: Dict[str, str]


class AzureBlobConnector:
    """
    Azure Blob Storage Connector
    
    Features:
    - Download files and folders
    - Sync local directory with blob container
    - List and search blobs
    - Upload files (optional)
    
    Usage:
        connector = AzureBlobConnector(config)
        connector.download_file("data/file.json", "local/file.json")
        connector.sync_folder("remote_folder/", "local_folder/")
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Azure Blob Connector
        
        Args:
            config: Azure configuration with:
                - connection_string: Azure storage connection string
                - account_name: Storage account name (alternative)
                - account_key: Storage account key (alternative)
                - container_name: Default container name
                - sas_token: SAS token (alternative auth)
        """
        self.config = config
        self.container_name = config.get("container_name", "data")
        
        # Initialize client
        self._init_client()
        
        logger.info(f"Initialized Azure Blob Connector for container: {self.container_name}")
    
    def _init_client(self):
        """Initialize Azure Blob client"""
        from azure.storage.blob import BlobServiceClient, ContainerClient
        
        connection_string = self.config.get("connection_string") or os.getenv("AZURE_STORAGE_CONNECTION_STRING")
        
        if connection_string:
            self.service_client = BlobServiceClient.from_connection_string(connection_string)
        else:
            # Use account name/key
            account_name = self.config.get("account_name") or os.getenv("AZURE_STORAGE_ACCOUNT")
            account_key = self.config.get("account_key") or os.getenv("AZURE_STORAGE_KEY")
            sas_token = self.config.get("sas_token") or os.getenv("AZURE_STORAGE_SAS")
            
            if not account_name:
                raise ValueError("Azure storage requires connection_string or account_name")
            
            account_url = f"https://{account_name}.blob.core.windows.net"
            
            if account_key:
                self.service_client = BlobServiceClient(
                    account_url=account_url,
                    credential=account_key
                )
            elif sas_token:
                self.service_client = BlobServiceClient(
                    account_url=f"{account_url}?{sas_token}"
                )
            else:
                raise ValueError("Azure storage requires account_key or sas_token")
        
        self.container_client = self.service_client.get_container_client(self.container_name)
    
    def list_blobs(
        self,
        prefix: Optional[str] = None,
        include_metadata: bool = False
    ) -> List[BlobInfo]:
        """
        List blobs in container
        
        Args:
            prefix: Filter blobs by prefix (folder path)
            include_metadata: Include blob metadata
            
        Returns:
            List of BlobInfo objects
        """
        blobs = []
        
        for blob in self.container_client.list_blobs(name_starts_with=prefix):
            blobs.append(BlobInfo(
                name=blob.name,
                size=blob.size,
                last_modified=blob.last_modified,
                content_type=blob.content_settings.content_type if blob.content_settings else "unknown",
                metadata=blob.metadata if include_metadata else {}
            ))
        
        return blobs
    
    def download_file(
        self,
        blob_name: str,
        local_path: str,
        overwrite: bool = True
    ) -> bool:
        """
        Download a single file from blob storage
        
        Args:
            blob_name: Name of blob to download
            local_path: Local path to save file
            overwrite: Overwrite existing file
            
        Returns:
            True if successful
        """
        try:
            local_file = Path(local_path)
            
            if local_file.exists() and not overwrite:
                logger.info(f"File exists, skipping: {local_path}")
                return True
            
            # Ensure directory exists
            local_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Download
            blob_client = self.container_client.get_blob_client(blob_name)
            
            with open(local_path, "wb") as f:
                download_stream = blob_client.download_blob()
                f.write(download_stream.readall())
            
            logger.info(f"Downloaded: {blob_name} -> {local_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to download {blob_name}: {e}")
            return False
    
    def download_folder(
        self,
        blob_prefix: str,
        local_folder: str,
        overwrite: bool = True
    ) -> int:
        """
        Download all blobs with a prefix to local folder
        
        Args:
            blob_prefix: Prefix (folder) to download
            local_folder: Local folder to save files
            overwrite: Overwrite existing files
            
        Returns:
            Number of files downloaded
        """
        count = 0
        blobs = self.list_blobs(prefix=blob_prefix)
        
        for blob in blobs:
            # Calculate relative path
            relative_path = blob.name[len(blob_prefix):].lstrip("/")
            local_path = os.path.join(local_folder, relative_path)
            
            if self.download_file(blob.name, local_path, overwrite):
                count += 1
        
        logger.info(f"Downloaded {count} files from {blob_prefix}")
        return count
    
    def sync_folder(
        self,
        blob_prefix: str,
        local_folder: str,
        delete_extra: bool = False
    ) -> Dict[str, int]:
        """
        Sync local folder with blob storage
        
        Only downloads new or modified files.
        
        Args:
            blob_prefix: Prefix (folder) to sync
            local_folder: Local folder to sync
            delete_extra: Delete local files not in blob
            
        Returns:
            Dict with counts: downloaded, skipped, deleted
        """
        stats = {"downloaded": 0, "skipped": 0, "deleted": 0}
        local_base = Path(local_folder)
        local_base.mkdir(parents=True, exist_ok=True)
        
        # Get blob listing
        blobs = self.list_blobs(prefix=blob_prefix)
        blob_names = set()
        
        for blob in blobs:
            relative_path = blob.name[len(blob_prefix):].lstrip("/")
            local_path = local_base / relative_path
            blob_names.add(relative_path)
            
            # Check if download needed
            if local_path.exists():
                local_mtime = datetime.fromtimestamp(local_path.stat().st_mtime)
                if blob.last_modified.replace(tzinfo=None) <= local_mtime:
                    stats["skipped"] += 1
                    continue
            
            if self.download_file(blob.name, str(local_path)):
                stats["downloaded"] += 1
        
        # Delete extra local files if requested
        if delete_extra:
            for local_file in local_base.rglob("*"):
                if local_file.is_file():
                    relative = local_file.relative_to(local_base)
                    if str(relative) not in blob_names:
                        local_file.unlink()
                        stats["deleted"] += 1
        
        logger.info(f"Sync complete: {stats}")
        return stats
    
    def download_text(self, blob_name: str) -> str:
        """Download blob as text"""
        blob_client = self.container_client.get_blob_client(blob_name)
        return blob_client.download_blob().readall().decode('utf-8')
    
    def download_json(self, blob_name: str) -> Any:
        """Download blob as JSON"""
        text = self.download_text(blob_name)
        return json.loads(text)
    
    def upload_file(
        self,
        local_path: str,
        blob_name: str,
        overwrite: bool = True,
        metadata: Optional[Dict[str, str]] = None
    ) -> bool:
        """
        Upload a file to blob storage
        
        Args:
            local_path: Local file path
            blob_name: Destination blob name
            overwrite: Overwrite existing blob
            metadata: Optional blob metadata
            
        Returns:
            True if successful
        """
        try:
            blob_client = self.container_client.get_blob_client(blob_name)
            
            with open(local_path, "rb") as f:
                blob_client.upload_blob(
                    f,
                    overwrite=overwrite,
                    metadata=metadata
                )
            
            logger.info(f"Uploaded: {local_path} -> {blob_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to upload {local_path}: {e}")
            return False
    
    def upload_text(
        self,
        text: str,
        blob_name: str,
        overwrite: bool = True
    ) -> bool:
        """Upload text content to blob"""
        try:
            blob_client = self.container_client.get_blob_client(blob_name)
            blob_client.upload_blob(text.encode('utf-8'), overwrite=overwrite)
            return True
        except Exception as e:
            logger.error(f"Failed to upload text to {blob_name}: {e}")
            return False
    
    def upload_json(
        self,
        data: Any,
        blob_name: str,
        overwrite: bool = True
    ) -> bool:
        """Upload JSON data to blob"""
        return self.upload_text(json.dumps(data, indent=2), blob_name, overwrite)
    
    def blob_exists(self, blob_name: str) -> bool:
        """Check if blob exists"""
        blob_client = self.container_client.get_blob_client(blob_name)
        return blob_client.exists()
    
    def delete_blob(self, blob_name: str) -> bool:
        """Delete a blob"""
        try:
            blob_client = self.container_client.get_blob_client(blob_name)
            blob_client.delete_blob()
            logger.info(f"Deleted blob: {blob_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete {blob_name}: {e}")
            return False
    
    def get_blob_url(self, blob_name: str, expiry_hours: int = 1) -> str:
        """
        Get a SAS URL for blob access
        
        Args:
            blob_name: Blob name
            expiry_hours: URL expiry time in hours
            
        Returns:
            SAS URL for blob
        """
        from azure.storage.blob import generate_blob_sas, BlobSasPermissions
        from datetime import timedelta
        
        blob_client = self.container_client.get_blob_client(blob_name)
        
        sas_token = generate_blob_sas(
            account_name=self.service_client.account_name,
            container_name=self.container_name,
            blob_name=blob_name,
            account_key=self.config.get("account_key"),
            permission=BlobSasPermissions(read=True),
            expiry=datetime.utcnow() + timedelta(hours=expiry_hours)
        )
        
        return f"{blob_client.url}?{sas_token}"
    
    def health_check(self) -> bool:
        """Check connection health"""
        try:
            # Try to list blobs (limited)
            list(self.container_client.list_blobs(results_per_page=1))
            return True
        except Exception as e:
            logger.error(f"Azure health check failed: {e}")
            return False


# ============================================================
# Convenience Functions
# ============================================================

def create_azure_connector_from_yaml(yaml_path: str) -> AzureBlobConnector:
    """
    Create AzureBlobConnector from YAML configuration file
    
    Args:
        yaml_path: Path to storage.yaml file
        
    Returns:
        Configured AzureBlobConnector instance
    """
    import yaml
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return AzureBlobConnector(config.get("azure_blob", {}))


class MockAzureBlobConnector:
    """
    Mock connector for testing without Azure
    
    Reads/writes to local filesystem instead of Azure.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.local_root = config.get("local_fallback_path", "./data/azure_mock")
        Path(self.local_root).mkdir(parents=True, exist_ok=True)
        logger.info(f"Using mock Azure connector with root: {self.local_root}")
    
    def list_blobs(self, prefix: Optional[str] = None) -> List[BlobInfo]:
        base = Path(self.local_root)
        if prefix:
            base = base / prefix
        
        blobs = []
        if base.exists():
            for f in base.rglob("*"):
                if f.is_file():
                    blobs.append(BlobInfo(
                        name=str(f.relative_to(self.local_root)),
                        size=f.stat().st_size,
                        last_modified=datetime.fromtimestamp(f.stat().st_mtime),
                        content_type="application/octet-stream",
                        metadata={}
                    ))
        return blobs
    
    def download_file(self, blob_name: str, local_path: str, overwrite: bool = True) -> bool:
        import shutil
        src = Path(self.local_root) / blob_name
        if src.exists():
            Path(local_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, local_path)
            return True
        return False
    
    def download_text(self, blob_name: str) -> str:
        path = Path(self.local_root) / blob_name
        return path.read_text(encoding='utf-8')
    
    def download_json(self, blob_name: str) -> Any:
        return json.loads(self.download_text(blob_name))
    
    def upload_text(self, text: str, blob_name: str, overwrite: bool = True) -> bool:
        path = Path(self.local_root) / blob_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        return True
    
    def health_check(self) -> bool:
        return True
