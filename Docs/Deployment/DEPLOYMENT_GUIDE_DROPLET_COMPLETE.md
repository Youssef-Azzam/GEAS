# 🚀 Droplet vs App Platform - Complete Comparison & Deployment Guide

**Your Situation**: $200 credit, 2 domains (ussee.dev, geas.live), want to deploy NOW

---

## 💰 COST COMPARISON

### Option A: App Platform (EASIER)
```
Monthly Cost:        $12
Your Credit:         $200
Duration:            16+ MONTHS

Work Required:       5 minutes (GitHub connect + click deploy)
Maintenance:         0 (fully managed by DigitalOcean)
Learning Curve:      Easy
Control:             Limited
Result:              ✅ Dashboard live, professionally managed
```

### Option B: Droplet (WHAT YOU WANT)
```
Monthly Cost:        $6 (2GB RAM basic) or $4 (1GB RAM minimal)
Your Credit:         $200
Duration:            33+ MONTHS ($200 ÷ $6 = 33 months!)

Work Required:       2-3 hours (setup, deploy, SSL)
Maintenance:         Ongoing (monitoring, updates)
Learning Curve:      Moderate
Control:             Full - you own the server
Result:              ✅ More control, better learning, CHEAPER longer-term
```

### 🏆 VERDICT
**IF YOU WANT:**
- ✅ Learning → **DROPLET** (you learn DevOps)
- ✅ Cheapest for 1+ year → **DROPLET** ($4-6/mo = $48-72/yr)
- ✅ Least effort → **APP PLATFORM** ($12/mo = $144/yr)
- ✅ Most control → **DROPLET**

**RECOMMENDATION**: Use **DROPLET** if you have 2-3 hours this week. Otherwise App Platform.

---

## ✅ WHAT YOU HAVE

```
✅ GitHub repo with React dashboard (dashboard_v3/)
✅ $200 DigitalOcean credit
✅ Two domains:
   - ussee.dev (expires Apr 9 2027)
   - geas.live (expires Apr 9 2027)
✅ Both on name.com (need DNS config)
```

## ❌ WHAT YOU'RE MISSING

```
For Droplet:
❌ Droplet created (we'll create it)
❌ SSH key pair (we'll create it)
❌ Node.js installed on server (we'll install)
❌ Project deployed to server (we'll deploy)
❌ Nginx reverse proxy (we'll configure)
❌ SSL certificate (Let's Encrypt - free)
❌ Domain DNS pointing to Droplet IP (we'll configure)
```

---

## 🔧 COMPLETE A-Z DEPLOYMENT GUIDE FOR DROPLET

### PHASE 1: Create Droplet (10 min)

#### Step 1: Go to DigitalOcean Dashboard
```
URL: https://cloud.digitalocean.com
Login with your account
You'll see: "Balance: $0.00" and "Credits: $200.00"
```

#### Step 2: Create New Droplet
```
1. Click "Create" button (top right)
2. Select "Droplets"
3. You'll see creation form
```

#### Step 3: Choose Operating System
```
Under "Choose an image":
Select: Ubuntu 22.04 (LTS)
✅ Most common, well-documented
```

#### Step 4: Choose Size
```
For React dashboard (lightweight):

Option A - Budget ($4/month)
├─ 1GB RAM
├─ 1vCPU
├─ 25GB SSD
└─ Basic performance ✓

Option B - Recommended ($6/month)
├─ 2GB RAM
├─ 1vCPU
├─ 50GB SSD
└─ Better performance, plenty of headroom ✓ CHOOSE THIS

Option C - Powerful ($12/month)
├─ 4GB RAM
├─ 2vCPU
├─ 80GB SSD
└─ Overkill for demo
```

**Pick**: $6/month (2GB RAM) - best balance

#### Step 5: Choose Region
```
Under "Choose a datacenter region":
Pick: Frankfurt (Europe) or New York (North America)

Recommendation: Closest to your location
- Germany? → Frankfurt
- Europe? → Frankfurt
- US? → New York
```

#### Step 6: Authentication
```
IMPORTANT - Two options:

Option A: SSH Key (Recommended, more secure)
1. Click "New SSH Key"
2. Name it: "My Laptop Key"
3. Paste your public SSH key (or generate one)
4. Click "Add SSH Key"

Option B: Password (Easier for first time)
1. Select "One-time Password"
2. Check email for rootPassword after creation
3. Login via `ssh root@[DROPLET-IP]`
4. Change password immediately
```

**For now**: Use **one-time password** (easier)

#### Step 7: Finalize
```
1. Hostname: "dashboard" or "grid-ev"
2. Backups: OFF (for demo)
3. VPC: Default
4. Tags: "dashboard" (for organizing)
5. Click "Create Droplet" (bottom right)
```

#### Step 8: Wait for Creation
```
- Spinning circle appears
- Takes 30-60 seconds
- You'll see green checkmark when ready
- Droplet gets assigned an IP address
  Example: 203.0.113.42
⏱️ NOTE THIS IP ADDRESS - you'll need it soon!
```

---

### PHASE 2: Connect to Droplet & Install Dependencies (15 min)

#### Step 1: Get Droplet IP
```
After creation, DigitalOcean shows:
IP Address: 203.0.113.42 (example)
```

#### Step 2: Get Root Password
```
Check your email (the one associated with DigitalOcean)
Subject: "Your Droplet Credentials"
Contains: root password
```

#### Step 3: Open Terminal/Console

**Windows:**
- Open Command Prompt or PowerShell
- Type: `ssh root@203.0.113.42` (use your IP)
- Paste password when asked

**Mac/Linux:**
- Open Terminal
- Type: `ssh root@203.0.113.42`
- Paste password when asked

#### Step 4: First Login (Change Password)
```bash
# You'll see:
# root@203.0.113.42's password: [paste password]

# Enter password (won't show characters, that's normal)
# Press Enter

# You'll see:
# (Current) UNIX password: [paste same password]
# New password: [type NEW password - make it strong!]
# Retype new password: [confirm]
```

#### Step 5: Update System
```bash
# Copy and paste this:
apt update && apt upgrade -y

# Wait for completion (1-2 minutes)
```

#### Step 6: Install Node.js & npm
```bash
# Copy and paste:
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt-get install -y nodejs

# Verify installation:
node --version
npm --version

# Should show:
# v20.x.x
# 10.x.x
```

#### Step 7: Install Git
```bash
sudo apt update
sudo apt install -y git
```

#### Step 8: Install Nginx (Reverse Proxy)
```bash
sudo apt install -y nginx
sudo systemctl start nginx
sudo systemctl enable nginx

# Verify:
sudo systemctl status nginx
```

---

### PHASE 3: Deploy Your Dashboard to Droplet (20 min)

#### Step 1: Clone Your Repository
```bash
# SSH into droplet first (if disconnected):
ssh root@203.0.113.42

# Navigate to /home:
cd /home

# Clone your dashboard repo:
git clone https://github.com/YOUR-USERNAME/grid-ev-advisory.git

cd grid-ev-advisory/dashboard_v3

# Verify files:
ls -la
```

#### Step 2: Install Dependencies
```bash
npm install

# Wait for completion (3-5 minutes)
# You'll see "added XXX packages"
```

#### Step 3: Build React App
```bash
npm run build

# This creates a "dist" folder with optimized files
# Takes 1-2 minutes
# When done, you'll see "dist/" folder
```

#### Step 4: Install PM2 (Process Manager)
```bash
# Keep your app running even if server restarts
npm install -g pm2

# Start your app with PM2:
pm2 start npm --name dashboard -- run preview

# Make it restart on reboot:
pm2 startup
pm2 save
```

verify it's running:
```bash
pm2 list

# You should see:
# ┌───────────┬────┬──────┬────────┐
# │ dashboard │ 0  │ fork │ online │
# └───────────┴────┴──────┴────────┘
```

---

### PHASE 4: Configure Nginx (10 min)

#### Step 1: Create Nginx Config
```bash
# Edit nginx config:
sudo nano /etc/nginx/sites-available/dashboard

# Paste this entire block:
```

```nginx
server {
    listen 80;
    server_name ussee.dev geas.live;

    client_max_body_size 20M;

    location / {
        proxy_pass http://localhost:5173;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_cache_bypass $http_upgrade;
    }
}
```

#### Step 2: Enable Config
```bash
# Create symbolic link:
sudo ln -s /etc/nginx/sites-available/dashboard /etc/nginx/sites-enabled/

# Test syntax:
sudo nginx -t

# You should see:
# nginx: the configuration file /etc/nginx/nginx.conf syntax is ok
# nginx: configuration file /etc/nginx/nginx.conf test is successful
```

#### Step 3: Restart Nginx
```bash
sudo systemctl restart nginx
```

---

### PHASE 5: Setup SSL Certificate (5 min)

#### Step 1: Install Certbot
```bash
sudo apt install -y certbot python3-certbot-nginx
```

#### Step 2: Get Free Certificate
```bash
# Replace with your domain:
sudo certbot certonly --nginx -d ussee.dev -d geas.live

# Follow prompts:
# 1. Enter email (your email)
# 2. Agree to terms (Y)
# 3. Share email? (N)

# You'll see:
# Successfully received certificate at /etc/letsencrypt/live/ussee.dev/fullchain.pem
```

#### Step 3: Update Nginx Config
```bash
sudo nano /etc/nginx/sites-available/dashboard

# Replace entire content with:
```

```nginx
server {
    listen 80;
    server_name ussee.dev geas.live;
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name ussee.dev geas.live;

    ssl_certificate /etc/letsencrypt/live/ussee.dev/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/ussee.dev/privkey.pem;

    client_max_body_size 20M;

    location / {
        proxy_pass http://localhost:5173;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_cache_bypass $http_upgrade;
    }
}
```

#### Step 4: Restart Nginx Again
```bash
sudo nginx -t
sudo systemctl restart nginx
```

---

### PHASE 6: Configure DNS on name.com (10 min)

#### Step 1: Get Your Droplet IP
```
From DigitalOcean dashboard:
Copy your Droplet's public IP address
Example: 203.0.113.42
```

#### Step 2: Login to name.com
```
URL: https://www.name.com
Login with your account
Click "My Domains"
```

#### Step 3: Configure ussee.dev

1. Click **ussee.dev**
2. Go to **DNS Settings** tab
3. Find or create **A Record**:
   ```
   Type: A
   Name: @ (or leave blank)
   Value: 203.0.113.42 (your Droplet IP)
   TTL: 3600
   ```
4. **Save**

#### Step 4: Configure geas.live
```
Repeat same steps as ussee.dev
A Record:
   Type: A
   Name: @
   Value: 203.0.113.42
   TTL: 3600
```

#### Step 5: Wait for DNS Propagation
```
⏳ Takes 24-48 hours for full propagation

During this time:
- Some users might not see your site yet
- That's normal!
- After 48 hours: 100% of users can access
```

---

## ✅ TESTING CHECKLIST

### After Droplet Setup
- [ ] SSH login works (`ssh root@[IP]`)
- [ ] Node.js installed (`node --version` shows v20+)
- [ ] Git installed (`git --version` shows version)
- [ ] Nginx running (`sudo systemctl status nginx`)
- [ ] PM2 running (`pm2 list` shows dashboard online)

### After Dashboard Deploy
- [ ] Code cloned to droplet
- [ ] npm install completed
- [ ] npm run build succeeded
- [ ] PM2 dashboard process running

### After Nginx Config
- [ ] `sudo nginx -t` passes
- [ ] HTTP requests work (might be slow, that's OK)

### After SSL Setup
- [ ] Certificate obtained (check `/etc/letsencrypt/live/ussee.dev/`)
- [ ] HTTPS config loaded
- [ ] HTTP redirects to HTTPS ✅

### After DNS Setup (wait 24-48h)
- [ ] `nslookup ussee.dev` returns your Droplet IP
- [ ] `ping ussee.dev` responds
- [ ] Open browser: `https://ussee.dev` → Dashboard loads! ✅

---

## 💡 ONGOING MAINTENANCE

### Weekly
- Check app is running: `pm2 list`
- Restart if needed: `pm2 restart dashboard`

### Monthly
- Check logs: `pm2 logs dashboard`
- Update system: `sudo apt update && sudo apt upgrade`

### Yearly
- SSL auto-renews (Let's Encrypt handles it)
- Domain renews on name.com (set calendar reminder)

---

## 🆘 TROUBLESHOOTING

### Droplet Won't Connect
```
Error: "Connection refused"
Solution:
1. Verify IP address from dashboard
2. Check firewall (DigitalOcean → Networking → Firewall)
3. Try different network (mobile hotspot)
```

### Port 80/443 Already in Use
```
Error: "Address already in use"
Solution:
sudo lsof -i :80
sudo lsof -i :443
# Kill processes if needed
```

### Domain Not Resolving
```
Error: "ERR_NAME_NOT_RESOLVED"
Solution:
1. Wait 24-48 hours for DNS propagation
2. Check name.com DNS settings (A record with correct IP)
3. Use: https://www.whatsmydns.net to check status
```

### PM2 App Not Running
```
Check status: pm2 list
Restart: pm2 restart dashboard
View logs: pm2 logs dashboard
```

### SSL Certificate Issue
```
Check certificate: sudo certbot certificates
Renew manually: sudo certbot renew
Auto-renewal: sudo systemctl status certbot.timer
```

---

## 📊 FINAL COST ANALYSIS

### Droplet Path (What You're Doing)
```
Droplet ($6/month):        $200 ÷ $6 = 33 MONTHS ✅
Domains (you already paid): $0 per month ✅
SSL Certificate:           FREE (Let's Encrypt) ✅

Total for 1 year:          $72
Total for 2 years:         $144
Still have $50+ credit remaining!
```

### App Platform Path (Alternative)
```
App Platform ($12/month):  $200 ÷ $12 = 16 MONTHS
Domains (you already paid): $0 per month
SSL Certificate:           Included ✅

Total for 1 year:          $144
Total for 2 years:         $288 (over budget!)
```

### 🏆 WINNER: DROPLET
- **Cheaper**: $72/yr vs $144/yr
- **More control**: You own & manage server
- **Better learning**: Understand DevOps
- **Longer**: Can keep running 33+ months on credit

---

## ⏱️ TOTAL DEPLOYMENT TIME

```
PHASE 1 (Create Droplet):           10 min
PHASE 2 (Setup & Dependencies):     15 min
PHASE 3 (Deploy Dashboard):         20 min
PHASE 4 (Configure Nginx):          10 min
PHASE 5 (Setup SSL):                 5 min
PHASE 6 (Configure DNS):            10 min
────────────────────────────────────────
TOTAL:                              70 min (1 hour 10 min)

Then wait: 24-48 hours for DNS propagation

Then: ✅ LIVE at ussee.dev and geas.live!
```

---

## 🎯 SUMMARY

**Your Path Forward:**
1. ✅ You have 2 domains on name.com
2. ✅ You have $200 DigitalOcean credit
3. ✅ You have React dashboard ready
4. 🔄 Create $6/month Droplet (from this guide)
5. 🔄 Deploy dashboard (from this guide)
6. 🔄 Point DNS to Droplet (from this guide)
7. ✅ LIVE in ~70 minutes + 24-48h DNS wait
8. ✅ Costs only $6-12/month → $72-144/year

**Result**: Professional deployment, full control, great learning, saves money!

**Ready to start?** Any questions about the steps?
