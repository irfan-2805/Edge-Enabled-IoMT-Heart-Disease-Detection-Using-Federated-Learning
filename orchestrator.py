"""
Simulation Orchestrator
Manages FL server and client processes, started/stopped from frontend
"""

import os
import sys
import subprocess
import signal
import time
import threading
from typing import Optional, List, Dict
from dataclasses import dataclass, field

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class ProcessInfo:
    """Information about a running process."""
    process: subprocess.Popen
    name: str
    started_at: float
    

class SimulationOrchestrator:
    """
    Orchestrates FL server and client processes.
    Allows starting/stopping simulation from frontend.
    """
    
    def __init__(self):
        self.server_process: Optional[ProcessInfo] = None
        self.client_processes: Dict[str, ProcessInfo] = {}
        self.is_running = False
        self.lock = threading.Lock()
        
    def get_status(self) -> dict:
        """Get current simulation status."""
        with self.lock:
            return {
                "is_running": self.is_running,
                "server_running": self.server_process is not None,
                "clients_running": list(self.client_processes.keys()),
                "num_clients": len(self.client_processes),
            }
    
    def start_simulation(self, num_clients: int = 3) -> dict:
        """
        Start FL server and clients.
        
        Args:
            num_clients: Number of clients to start (1-3)
        
        Returns:
            Status dict with success/error message
        """
        with self.lock:
            if self.is_running:
                return {"success": False, "message": "Simulation already running"}
            
            try:
                # Kill any existing process on port 8080 (Windows)
                if os.name == 'nt':
                    try:
                        # Find and kill process on port 8080
                        import subprocess as sp
                        result = sp.run(
                            ['netstat', '-ano'],
                            capture_output=True, text=True, timeout=5
                        )
                        for line in result.stdout.split('\n'):
                            if ':8080' in line and 'LISTENING' in line:
                                parts = line.split()
                                if parts:
                                    pid = parts[-1]
                                    try:
                                        sp.run(['taskkill', '/F', '/PID', pid], 
                                               capture_output=True, timeout=5)
                                        print(f"Killed orphan process on port 8080 (PID: {pid})")
                                        time.sleep(1)
                                    except:
                                        pass
                    except Exception as e:
                        print(f"Port cleanup warning: {e}")
                
                # Cleanup previous session artifacts (Explicit cleanup by orchestrator)
                # 1. Global Model
                global_model_path = os.path.join(PROJECT_ROOT, "server", "global_model", "global_model.pt")
                if os.path.exists(global_model_path):
                    try:
                        os.remove(global_model_path)
                    except Exception as e:
                        print(f"Cleanup warning (global model): {e}")

                # 2. Metrics
                metrics_path = os.path.join(PROJECT_ROOT, "server", "metrics.json")
                if os.path.exists(metrics_path):
                    try:
                        os.remove(metrics_path)
                    except Exception as e:
                        print(f"Cleanup warning (metrics): {e}")

                # 3. Client Models
                clients_dir = os.path.join(PROJECT_ROOT, "clients")
                if os.path.exists(clients_dir):
                    for client_id in os.listdir(clients_dir):
                        client_path = os.path.join(clients_dir, client_id)
                        if os.path.isdir(client_path):
                            local_model = os.path.join(client_path, "local_model.pt")
                            if os.path.exists(local_model):
                                try:
                                    os.remove(local_model)
                                    print(f"Deleted local model for {client_id}")
                                except Exception as e:
                                    print(f"Cleanup warning (client {client_id}): {e}")

                # Create log directory
                log_dir = os.path.join(PROJECT_ROOT, "logs")
                os.makedirs(log_dir, exist_ok=True)
                
                # Start server with log file
                server_script = os.path.join(PROJECT_ROOT, "server", "server.py")
                server_log = open(os.path.join(log_dir, "server.log"), "w")
                
                self.server_process = ProcessInfo(
                    process=subprocess.Popen(
                        [sys.executable, "-u", server_script],  # -u for unbuffered output
                        cwd=PROJECT_ROOT,
                        stdout=server_log,
                        stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
                    ),
                    name="FL Server",
                    started_at=time.time()
                )
                
                print(f"Started FL Server (PID: {self.server_process.process.pid})")
                print(f"Server logs: {os.path.join(log_dir, 'server.log')}")
                
                # Wait for server to initialize
                time.sleep(3)
                
                # Check if server is still running
                if self.server_process.process.poll() is not None:
                    # Read error from log file
                    server_log.close()
                    with open(os.path.join(log_dir, "server.log"), "r") as f:
                        error_log = f.read()
                    print(f"Server start error:\n{error_log}")
                    return {"success": False, "message": f"Server failed to start. Check logs/server.log"}
                
                # Start clients with log files
                client_ids = ["C001", "C002", "C003"][:num_clients]
                client_script = os.path.join(PROJECT_ROOT, "clients", "client.py")
                
                for client_id in client_ids:
                    client_log = open(os.path.join(log_dir, f"client_{client_id}.log"), "w")
                    proc = subprocess.Popen(
                        [sys.executable, "-u", client_script, "--client_id", client_id],
                        cwd=PROJECT_ROOT,
                        stdout=client_log,
                        stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
                    )
                    
                    self.client_processes[client_id] = ProcessInfo(
                        process=proc,
                        name=f"Client {client_id}",
                        started_at=time.time()
                    )
                    
                    print(f"Started Client {client_id} (PID: {proc.pid}) - logs: logs/client_{client_id}.log")
                    time.sleep(0.5)  # Small delay between clients
                
                self.is_running = True
                
                # Start background thread to monitor processes
                monitor_thread = threading.Thread(target=self._monitor_processes, daemon=True)
                monitor_thread.start()
                
                return {
                    "success": True,
                    "message": f"Simulation started with {num_clients} clients",
                    "server_pid": self.server_process.process.pid,
                    "client_pids": {cid: p.process.pid for cid, p in self.client_processes.items()}
                }
                
            except Exception as e:
                self.stop_simulation()
                return {"success": False, "message": f"Failed to start: {str(e)}"}
    
    def stop_simulation(self) -> dict:
        """Stop all running processes."""
        with self.lock:
            stopped = []
            
            # Stop clients first
            for client_id, proc_info in list(self.client_processes.items()):
                try:
                    if proc_info.process.poll() is None:
                        if os.name == 'nt':
                            import subprocess as sp
                            sp.run(['taskkill', '/F', '/T', '/PID', str(proc_info.process.pid)], capture_output=True)
                        else:
                            os.killpg(os.getpgid(proc_info.process.pid), signal.SIGTERM)
                        stopped.append(client_id)
                except Exception as e:
                    print(f"Error stopping client {client_id}: {e}")
            
            self.client_processes.clear()
            
            # Stop server
            if self.server_process:
                try:
                    if self.server_process.process.poll() is None:
                        if os.name == 'nt':
                            import subprocess as sp
                            sp.run(['taskkill', '/F', '/T', '/PID', str(self.server_process.process.pid)], capture_output=True)
                        else:
                            os.killpg(os.getpgid(self.server_process.process.pid), signal.SIGTERM)
                        stopped.append("server")
                except Exception as e:
                    print(f"Error stopping server: {e}")
                
                self.server_process = None
            
            self.is_running = False
            
            return {
                "success": True,
                "message": f"Stopped: {', '.join(stopped) if stopped else 'nothing was running'}",
                "stopped": stopped
            }
    
    def reset_simulation(self) -> dict:
        """Stop simulation and completely reset all training data and models."""
        # 1. Terminate all processes
        stop_result = self.stop_simulation()
        
        # 2. Cleanup previous session artifacts
        # Global Model
        global_model_path = os.path.join(PROJECT_ROOT, "server", "global_model", "global_model.pt")
        if os.path.exists(global_model_path):
            try:
                os.remove(global_model_path)
            except Exception:
                pass

        # Metrics
        metrics_path = os.path.join(PROJECT_ROOT, "server", "metrics.json")
        if os.path.exists(metrics_path):
            try:
                os.remove(metrics_path)
            except Exception:
                pass

        # Client Models
        clients_dir = os.path.join(PROJECT_ROOT, "clients")
        if os.path.exists(clients_dir):
            for client_id in os.listdir(clients_dir):
                client_path = os.path.join(clients_dir, client_id)
                if os.path.isdir(client_path):
                    local_model = os.path.join(client_path, "local_model.pt")
                    if os.path.exists(local_model):
                        try:
                            os.remove(local_model)
                        except Exception:
                            pass
        
        return {
            "success": True,
            "message": "Simulation reset successfully",
            "stopped": stop_result.get("stopped", [])
        }
    
    def _monitor_processes(self):
        """Background thread to monitor process completion and auto-restart crashed processes."""
        restart_attempts = {}  # Track restart attempts per client
        max_restarts = 3
        
        while self.is_running:
            time.sleep(2)
            
            with self.lock:
                # Check if server finished or crashed
                if self.server_process:
                    poll_result = self.server_process.process.poll()
                    
                    if poll_result is not None:
                        if poll_result == 0:
                            print("FL Server completed successfully")
                            self.is_running = False
                            break
                        else:
                            print(f"FL Server crashed with exit code {poll_result}")
                            # Don't auto-restart server - let clients handle reconnection
                            self.is_running = False
                            break
                
                # Check clients and auto-restart if crashed unexpectedly
                completed_clients = []
                for client_id, proc_info in list(self.client_processes.items()):
                    poll_result = proc_info.process.poll()
                    
                    if poll_result is not None:
                        if poll_result == 0:
                            # Normal completion
                            print(f"Client {client_id} completed successfully")
                            completed_clients.append(client_id)
                        else:
                            # Client crashed - try to restart
                            current_restarts = restart_attempts.get(client_id, 0)
                            
                            if current_restarts < max_restarts:
                                print(f"Client {client_id} crashed (exit code {poll_result}). Restarting...")
                                
                                try:
                                    client_script = os.path.join(PROJECT_ROOT, "clients", "client.py")
                                    proc = subprocess.Popen(
                                        [sys.executable, client_script, "--client_id", client_id],
                                        cwd=PROJECT_ROOT,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
                                    )
                                    
                                    self.client_processes[client_id] = ProcessInfo(
                                        process=proc,
                                        name=f"Client {client_id}",
                                        started_at=time.time()
                                    )
                                    
                                    restart_attempts[client_id] = current_restarts + 1
                                    print(f"Restarted Client {client_id} (PID: {proc.pid}) - attempt {current_restarts + 1}/{max_restarts}")
                                    
                                except Exception as e:
                                    print(f"Failed to restart client {client_id}: {e}")
                                    completed_clients.append(client_id)
                            else:
                                print(f"Client {client_id} max restarts ({max_restarts}) exceeded")
                                completed_clients.append(client_id)
                
                # Remove completed clients from tracking
                for client_id in completed_clients:
                    if client_id in self.client_processes:
                        del self.client_processes[client_id]
                
                # Check if all clients are done
                if len(self.client_processes) == 0 and not self.is_running:
                    print("All clients have finished")
                    break


# Global orchestrator instance
orchestrator = SimulationOrchestrator()

