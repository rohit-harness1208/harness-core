import os
from typing import Optional

import boto3

from libs.logging.logging import get_logger

logger = get_logger(__name__)


class DynamoDBService:
    """Centralized DynamoDB service with lazy initialization"""

    _instance: Optional["DynamoDBService"] = None
    _dynamodb = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_resource(self):
        """Get DynamoDB resource with lazy initialization"""
        if self._dynamodb is None:
            region = os.getenv("AWS_REGION", "us-west-2")
            logger.debug(f"Initializing DynamoDB connection for region: {region}")

            try:
                self._dynamodb = boto3.resource("dynamodb", region_name=region)
                logger.debug("DynamoDB connection established successfully")
            except Exception as e:
                logger.error(f"Failed to initialize DynamoDB: {e}")
                raise

        return self._dynamodb

    def get_table(self, table_name: str):
        """Get a DynamoDB table"""
        if not table_name:
            raise ValueError("Table name cannot be empty")

        dynamodb = self.get_resource()
        logger.debug(f"Getting DynamoDB table: {table_name}")
        return dynamodb.Table(table_name)


# Global instance
dynamodb_service = DynamoDBService()
